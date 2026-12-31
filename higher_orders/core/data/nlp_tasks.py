import torch
from torch.utils.data import Dataset
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel
import torch.nn.functional as F
import numpy as np
from torchvision import transforms

class SST2Dataset(Dataset):
    def __init__(self, split="train", token_num=128, tokenizer_source="meta-llama/Llama-3.2-1B", transform=None, max_num_samples=1000000):
        if split == 'test':
            split = 'validation' # test split does not have labels
        self.data = load_dataset("glue", "sst2", split=split)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.max_num_samples = max_num_samples 
        self.num_samples = min(len(self.data), self.max_num_samples)
        self.internal_indices = np.random.default_rng(42).permutation(len(self.data))[:self.num_samples]
        print(self.num_samples, self.max_num_samples)

        self.token_num = token_num
        self.transform = transform
        self.targets = np.array(self.data['label'])[self.internal_indices]

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        item = self.data[int(self.internal_indices[idx])]
        text, label = item["sentence"], item["label"]

        # Tokenize the text
        tokens = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.token_num,
            return_tensors="pt",
        )

        # Extract token IDs
        input_ids = tokens["input_ids"].squeeze(0)  # (token_num,)

        if self.transform:
            input_ids = self.transform(input_ids)

        return input_ids, torch.tensor(label, dtype=torch.long)

class LlamaEmbeddingTransform:
    MEAN = [0.0006102794432081282, -0.0012634649174287915, 0.000473751308163628]
    STD = [0.02124989591538906, 0.021432338282465935, 0.016669118776917458]
    NORMALIZATION = transforms.Normalize(MEAN, STD)
    def __init__(self, model_name="meta-llama/Llama-3.2-1B", no_normalization=True):
        self.model = AutoModel.from_pretrained(model_name)
        self.embedding_layer = self.model.get_input_embeddings() 
        self.model.eval() 
        self.model.requires_grad_(False)
        self.embedding_layer.requires_grad_(False)
        self.no_normalization = no_normalization

    def __call__(self, input_ids):
        image_size = [3, 28, 28]
        flattened_image_size = image_size[0] * image_size[1] * image_size[2]
        with torch.no_grad():
            embeddings = self.embedding_layer(input_ids)  
            if embeddings.shape[-1] < flattened_image_size:
                embeddings = torch.nn.functional.pad(embeddings, [0, flattened_image_size - embeddings.shape[-1]])
            embeddings = embeddings.unflatten(dim=0, sizes=[8, 8]).unflatten(dim=-1, sizes=image_size)
            embeddings = embeddings.permute(2, 0, 3, 1, 4).flatten(1, 2).flatten(-2, -1)

            if not self.no_normalization:
                embeddings = self.NORMALIZATION(embeddings)

            return embeddings
