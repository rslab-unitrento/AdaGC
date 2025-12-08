#!/usr/bin/env python3
"""
Script of testing multilabel models

@authors: Liu, Chenying; Perantoni, Gianmarco
"""
import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import lightning_test
import scripting

if __name__ == "__main__":
    scripting.logged_main(
        "Test multilabel model",
        lightning_test.test_multilabel_model,
    )