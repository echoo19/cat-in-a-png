# Data and provenance

A positive example has a domestic cat or kitten as the labeled primary subject. Dogs and all other labeled subjects count as negatives, including other felids. This is image classification, without localization or a guarantee about secondary subjects.

| Source | Selected pool after screening | Validation and test |
|---|---:|---|
| [Microsoft Cats and Dogs](https://www.microsoft.com/en-us/download/details.aspx?id=54765) | 10,468 cats, 10,468 dogs | Each split has 1,000 cats and 750 dogs |
| [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) | 4,485 cats, 9,897 others | Each has 500 cats and 32 from each of nine other labels |
| [Tiny ImageNet](https://cs231n.stanford.edu/tiny-imagenet-200.zip) | 1,498 cats, 19,695 others | Each has 75 cats and 537 others |
| [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) via [timm](https://huggingface.co/datasets/timm/oxford-iiit-pet) | 1,167 cats, 2,463 dogs | Separate test only, 1,169 cats and 2,476 dogs |

The 60,141 candidate training rows are shuffled by source each epoch. Use all 17,618 positives and 17,617 sampled negatives, approximately 58% from the combined Microsoft and Oxford dog pool, 24% from CIFAR and 18% from Tiny. Sampling is without replacement within an epoch. Inputs are RGB at 64². No outside trained classifier or feature extractor is involved.

Microsoft is shuffled with seed 1931, screened for corrupt, small and similar images, balanced, then split by class. CIFAR training and validation use disjoint portions of the official training set and the test portion uses the official test set. Tiny uses the training archive for training. All 500 training examples from each of n02123045, n02123394 and n02124075 count as cats. Sample up to 100 per other synset. We split its labeled validation set by synset for validation and test. Oxford uses the mirror’s train and test partitions.

A difference hash on luminance thumbnails, including horizontal flips, screens for visually similar images. We removed 19 training rows in the first mixed-source screen. Oxford was screened against those splits, the portrait, examples and prior retained Oxford images. A second, independently implemented 16 × 16 normalized correlation check at 0.965 removed six further training examples. See the JSON files here for thresholds, dropped IDs and match candidates. The 23 [Commons subjects and credits](../docs/sources.md) were reserved for demonstration. Repeated checks included both full and cropped thumbnails. Similarity checks are heuristic.

The [Microsoft data terms](audits/CDLA-Permissive-2.0.pdf) accompany two small RGB samples from that archive in [examples](../examples). The full datasets are fetched separately under their respective terms. The [split manifest](splits.csv) records source IDs, labels and SHA-256 digests of the 64 × 64 RGB bytes before augmentation for every retained example. See [index_data.py](index_data.py) for sample selection and verification.
