# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
import gzip
import html
import os
from functools import lru_cache

import ftfy
import regex as re

from collections import OrderedDict
from typing import Optional, Tuple, Type
import numpy as np

import torch
from torch import nn


TEXT_TEMPLATE = 'a photo of {}.' # 'a remote sensing image of the {}.'

CLASS_NAMES = {
    'AID': ['airplane',	'bare-soil', 'buildings', 'cars', 'chaparral', 'court',	'dock',	'field', 'grass', 'pavement', 'sand', 'sea', 'ship', 'tanks', 'trees', 'water'],
    'BENv2': ['urban fabric', 'industrial or commercial units', 'arable land', 'permanent crops', 'pastures', 
              'complex cultivation patterns', 'land principally occupied by agriculture, with significant areas of natural vegetation',
              'agro-forestry areas', 'broad-leaved forest', 'coniferous forest', 'mixed forest', 'natural grassland and sparsely vegetated areas',
              'moors, heathland and sclerophyllous vegetation', 'transitional woodland, shrub', 'beaches, dunes, sands', 'inland wetlands', 'coastal wetlands',
              'inland waters', 'marine waters'],
}

def compute_LLCR(y_hat, A, threshold=0.5):
    """
    Compute LLCR regularization.

    Args:
        y_hat: [N, L] model predictions (sigmoid outputs)
        A: [L, L] label correlation matrix
        threshold: threshold for binarizing predictions

    Returns:
        LLCR scalar
    """
    N, L = y_hat.shape
    LLCR_total = 0.0

    # Binarize predictions
    y_bin = (y_hat > threshold).float()  # [N, L]

    Np = 0
    for n in range(N):
        y_n = y_bin[n:n+1]  # [1, L]
        # Find positive predictions
        pos_idx = torch.nonzero(y_n[0]).squeeze(-1)  # indices of positive labels
        if len(pos_idx) == 0:
            continue

        # Step 1: construct mask M^n
        M_n = torch.zeros(L, L, device=y_hat.device)
        M_n[pos_idx, :] = 1.0  # rows corresponding to positive labels are 1

        # Step 2: mask the label correlation matrix
        masked_A = M_n * A  # element-wise multiplication

        # Step 3: construct Y^n
        Y_n = torch.zeros_like(masked_A)
        for ip in pos_idx:
            Y_n[ip, :] = y_hat[ip]  # replicate y^n along positive rows

        # Step 4: compute Euclidean distance row-wise
        dist = torch.sqrt(((Y_n - masked_A)**2).sum(dim=1))  # [L]
        LLCR_total += dist.sum() 
        Np += len(pos_idx)
        
    LLCR = LLCR_total / (Np*N) if Np > 0 else 0.0
    return LLCR


def get_text_encoder(ckpt_path_clip):
    text_enc = PromptEncoderCLIP(
        clip_embed_dim=512,
        context_length=77,
        vocab_size=49408,
        transformer_width=512,
        transformer_heads=8,
        transformer_layers=12,
        use_quick_gelu=False
    )

    sd = torch.load(ckpt_path_clip, map_location="cpu")
    missing_keys, unexpected_keys = text_enc.load_state_dict(sd, strict=False)
    if missing_keys:
        for mk in missing_keys:
            if mk.startswith('sam_prompt_encoder'):
                raise RuntimeError(f'Unexpected missing key when loading CLIP weights: {mk}')
    print("Successfully loaded CLIP weights")
    # set requires_grad=False
    for param in text_enc.parameters():
        param.requires_grad = False
    return text_enc

@torch.no_grad()
def get_text_similarity(model, tokenizer, device, dataset_name, similarity_type:str='euclidean', normalize:bool=True) -> torch.Tensor: 
    class_name_list = CLASS_NAMES[dataset_name]
    # get text embeddings
    text_tokens = prepare_text_prompt(model, tokenizer, class_name_list, device)
    text_embeds = model(text_tokens)  # [n_class, clip_embed_dim]
    if normalize:
        text_embeds_norm = text_embeds / text_embeds.norm(dim=-1, keepdim=True)
    else:
        text_embeds_norm = text_embeds
    # get similarity matrix
    if similarity_type == 'euclidean':
        # compute euclidean distance
        sim_matrix = pairwise_rbf(text_embeds_norm)  # [n_class, n_class]
    elif similarity_type == 'dot':
        sim_matrix = text_embeds_norm @ text_embeds_norm.t()  # [n_class, n_class]
    # normalize similarity matrix into [0,1]
    sim_matrix = (sim_matrix - sim_matrix.min()) / (sim_matrix.max() - sim_matrix.min())
    return sim_matrix


def pairwise_rbf(x: torch.Tensor) -> torch.Tensor:
    # x: [N, D]
    diffs = x.unsqueeze(1) - x.unsqueeze(0)   # [N, N, D]
    dist2 = (diffs ** 2).sum(dim=-1)          # squared L2 distance
    return torch.exp(-dist2)


def prepare_text_prompt(model, tokenizer, class_names, device):
    """ Tokenization of string inputs for the model. """
    truncate = False
    context_length = model.context_length

    # generate prompt texts and reprepare labels
    nc_total = len(class_names)
    # texts = [TEXT_PREFIX+class_name_dict[i] for i in range(nc_total)]
    texts = [TEXT_TEMPLATE.replace('{}', class_names[i]) for i in range(nc_total)]

    sot_token = tokenizer.encoder["<|startoftext|>"]
    eot_token = tokenizer.encoder["<|endoftext|>"]
    all_tokens = [[sot_token] + tokenizer.encode(text) + [eot_token] for text in texts]
    result = torch.zeros(len(all_tokens), context_length, dtype=torch.long, device=device)

    for i, tokens in enumerate(all_tokens):
        if len(tokens) > context_length:
            if truncate:
                tokens = tokens[:context_length]
                tokens[-1] = eot_token
            else:
                raise RuntimeError(f"Input {texts[i]} is too long for context length {context_length}")
        result[i, :len(tokens)] = torch.tensor(tokens, device=device)

    return result




class PromptEncoderCLIP(nn.Module):
    def __init__(self,
                 clip_embed_dim: int,
                #  embed_dim: int,
                 # text
                 context_length: int,
                 vocab_size: int,
                 transformer_width: int,
                 transformer_heads: int,
                 transformer_layers: int,
                 dtype: torch.dtype = torch.float32,
                 use_quick_gelu: bool = False
                 ):
        super().__init__()
        
        self.dtype = dtype
        self.context_length = context_length

        self.transformer = Transformer(
            width=transformer_width,
            layers=transformer_layers,
            heads=transformer_heads,
            attn_mask=self.build_attention_mask(),
            use_quick_gelu=use_quick_gelu
        )

        self.vocab_size = vocab_size
        self.token_embedding = nn.Embedding(vocab_size, transformer_width)
        self.positional_embedding = nn.Parameter(torch.empty(self.context_length, transformer_width))
        self.ln_final = LayerNorm(transformer_width)

        self.text_projection = nn.Parameter(torch.empty(transformer_width, clip_embed_dim))
        # self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        # convert CLIP embeddings to desired dimension
        # self.clip_fn = nn.Linear(clip_embed_dim, embed_dim, bias=True)
        # # for tokenization
        # self.tokenizer = SimpleTokenizer()

        self.initialize_parameters()

    def initialize_parameters(self):
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.positional_embedding, std=0.01)

        proj_std = (self.transformer.width ** -0.5) * ((2 * self.transformer.layers) ** -0.5)
        attn_std = self.transformer.width ** -0.5
        fc_std = (2 * self.transformer.width) ** -0.5
        for block in self.transformer.resblocks:
            nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
            nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
            nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
            nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)

        if self.text_projection is not None:
            nn.init.normal_(self.text_projection, std=self.transformer.width ** -0.5)

    def build_attention_mask(self):
        # lazily create causal attention mask, with full attention between the vision tokens
        # pytorch uses additive attention mask; fill with -inf
        mask = torch.empty(self.context_length, self.context_length)
        mask.fill_(float("-inf"))
        mask.triu_(1)  # zero out the lower diagonal
        return mask

    def encode_text(self, text):
        x = self.token_embedding(text).type(self.dtype)  # [n_class (n of text), n_ctx (context length, 77 by default), d_model]  d_model = 512 for Base; 768 for Large

        x = x + self.positional_embedding.type(self.dtype)
        # x = x.permute(1, 0, 2)  # NLD -> LND   # N = n_class, L = n_ctx, D = d_model   # for images: N->batch, L->H*W, D->C
        x = self.transformer(x) #, attn_mask=self.attn_mask)
        # x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)] @ self.text_projection   # text.argmax(dim=-1): transfer L=77 to 1

        return x

    def forward(self, text):
        x = self.encode_text(text)
        # x = self.clip_fn(x)  # [batch_size, n_prompt, d_model]
        return x  # [batch_size, n_prompt, clip_embed_dim]



# # # utils for PromptEncoderCLIP # # #
class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)
    

class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor = None, use_quick_gelu: bool = False):
        super().__init__()

        self.attn = nn.MultiheadAttention(d_model, n_head, batch_first=True)
        self.ln_1 = LayerNorm(d_model)
        gelu = QuickGELU if use_quick_gelu else nn.GELU
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", gelu()), #nn.GELU()), #QuickGELU()),    # by default, open clip uses GELU not QuickGELU 
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask

    def attention(self, x: torch.Tensor):
        self.attn_mask = self.attn_mask.to(dtype=x.dtype, device=x.device) if self.attn_mask is not None else None
        return self.attn(x, x, x, need_weights=False, attn_mask=self.attn_mask)[0]

    def forward(self, x: torch.Tensor):
        x = x + self.attention(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x
    

class Transformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, attn_mask: torch.Tensor = None, use_quick_gelu: bool = False):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.Sequential(*[ResidualAttentionBlock(width, heads, attn_mask, use_quick_gelu=use_quick_gelu) for _ in range(layers)])

    def forward(self, x: torch.Tensor):
        return self.resblocks(x)



@lru_cache()
def default_bpe():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "bpe_simple_vocab_16e6.txt.gz")


@lru_cache()
def bytes_to_unicode():
    """
    Returns list of utf-8 byte and a corresponding list of unicode strings.
    The reversible bpe codes work on unicode strings.
    This means you need a large # of unicode characters in your vocab if you want to avoid UNKs.
    When you're at something like a 10B token dataset you end up needing around 5K for decent coverage.
    This is a signficant percentage of your normal, say, 32K bpe vocab.
    To avoid that, we want lookup tables between utf-8 bytes and unicode strings.
    And avoids mapping to whitespace/control characters the bpe code barfs on.
    """
    bs = list(range(ord("!"), ord("~")+1))+list(range(ord("¡"), ord("¬")+1))+list(range(ord("®"), ord("ÿ")+1))
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8+n)
            n += 1
    cs = [chr(n) for n in cs]
    return dict(zip(bs, cs))


def get_pairs(word):
    """Return set of symbol pairs in a word.
    Word is represented as tuple of symbols (symbols being variable-length strings).
    """
    pairs = set()
    prev_char = word[0]
    for char in word[1:]:
        pairs.add((prev_char, char))
        prev_char = char
    return pairs


def basic_clean(text):
    text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    return text.strip()


def whitespace_clean(text):
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text


class SimpleTokenizer(object):
    def __init__(self, bpe_path: str = default_bpe()):
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        merges = gzip.open(bpe_path).read().decode("utf-8").split('\n')
        merges = merges[1:49152-256-2+1]
        merges = [tuple(merge.split()) for merge in merges]
        vocab = list(bytes_to_unicode().values())
        vocab = vocab + [v+'</w>' for v in vocab]
        for merge in merges:
            vocab.append(''.join(merge))
        vocab.extend(['<|startoftext|>', '<|endoftext|>'])
        self.encoder = dict(zip(vocab, range(len(vocab))))
        self.decoder = {v: k for k, v in self.encoder.items()}
        self.bpe_ranks = dict(zip(merges, range(len(merges))))
        self.cache = {'<|startoftext|>': '<|startoftext|>', '<|endoftext|>': '<|endoftext|>'}
        self.pat = re.compile(r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+""", re.IGNORECASE)

    def bpe(self, token):
        if token in self.cache:
            return self.cache[token]
        word = tuple(token[:-1]) + ( token[-1] + '</w>',)
        pairs = get_pairs(word)

        if not pairs:
            return token+'</w>'

        while True:
            bigram = min(pairs, key = lambda pair: self.bpe_ranks.get(pair, float('inf')))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                    new_word.extend(word[i:j])
                    i = j
                except:
                    new_word.extend(word[i:])
                    break

                if word[i] == first and i < len(word)-1 and word[i+1] == second:
                    new_word.append(first+second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            new_word = tuple(new_word)
            word = new_word
            if len(word) == 1:
                break
            else:
                pairs = get_pairs(word)
        word = ' '.join(word)
        self.cache[token] = word
        return word

    def encode(self, text):
        bpe_tokens = []
        text = whitespace_clean(basic_clean(text)).lower()
        for token in re.findall(self.pat, text):
            token = ''.join(self.byte_encoder[b] for b in token.encode('utf-8'))
            bpe_tokens.extend(self.encoder[bpe_token] for bpe_token in self.bpe(token).split(' '))
        return bpe_tokens

    def decode(self, tokens):
        text = ''.join([self.decoder[token] for token in tokens])
        text = bytearray([self.byte_decoder[c] for c in text]).decode('utf-8', errors="replace").replace('</w>', ' ')
        return text


if __name__ == "__main__":
    sim_type = 'dot'  # 'euclidean' or 'dot'
    norm = True
    dataset_name = 'BENv2'
    device = torch.device('cuda:0')
    import matplotlib.pyplot as plt
    ckpt_path_clip = 'checkpoints/RS5M_ViT-B-32.pt'
    text_encoder = get_text_encoder(ckpt_path_clip).to(device)
    tokenizer = SimpleTokenizer()
    sim_matrix = get_text_similarity(text_encoder, tokenizer, device, dataset_name, similarity_type=sim_type, normalize=norm)
    plt.figure()
    plt.imshow(sim_matrix.cpu().numpy(), interpolation='none')
    plt.colorbar()
    plt.title(f'{dataset_name}-Text Similarity Matrix ({sim_type.capitalize()}{"-normalized" if norm else ""})')
    plt.savefig(f'{dataset_name}-text_similarity_{sim_type}{"_norm" if norm else ""}.png', dpi=600)