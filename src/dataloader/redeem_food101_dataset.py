from .retrieval_dataset import RetrievalDataset


class Food101Dataset(RetrievalDataset):
    dataset_name = "food101"
    image_extension = "jpg"
    bank_splits = ("train",)
