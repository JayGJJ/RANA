from .retrieval_dataset import RetrievalDataset


class MMIMDbDataset(RetrievalDataset):
    dataset_name = "mmimdb"
    image_extension = "jpeg"
