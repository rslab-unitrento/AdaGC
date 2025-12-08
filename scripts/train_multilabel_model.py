#!/usr/bin/env python3
"""
Script of training multilabel models

@authors: Liu, Chenying; Perantoni, Gianmarco
"""
import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import lightning_training
import scripting

if __name__ == "__main__":
    scripting.logged_main(
        "Train multilabel model",
        lightning_training.train_multilabel_model,
    )
