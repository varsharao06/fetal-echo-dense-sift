# Fetal echocardiography with dense SIFT

**Team project · Varsha S Rao and collaborators**

How much of the variation in a 16-bin ultrasound texture histogram survives a reduction to six features? The original notebook reported **94.72% retained variance** across 47 images. That percentage describes the representation. It says nothing about disease detection.

## What the notebook recorded

| Stage | Recorded output |
|---|---:|
| Preprocessed grayscale images | 47 |
| Dense SIFT descriptors | 48,128 |
| Visual word histograms | 47 × 16 |
| Principal component features | 47 × 6 |
| Variance retained before scaling | 94.72% |

The notebook used 256 × 256 images and a stride of eight pixels on both axes. This gives 32 × 32 positions per image and 47 × 1,024 = 48,128 descriptors in total. The 47 images do not establish a count of independent patients.

The saved run stopped at the split because the labels file was missing. The notebook fitted the vocabulary, PCA and scaling on the full collection. For any future supervised evaluation, first establish patient groups and reserve evaluation patients. Fit the transformations only on training patients and apply those fitted transformations to held-out patients.

## From pixels to features

1. Resize the grayscale image, inpaint small bright contours, denoise, sharpen and apply local contrast enhancement. Inpainting may alter anatomy and cannot guarantee removal of identifying text. Only use authorized, de-identified inputs.
2. Compute a 128-value SIFT descriptor at each grid position. The separate segmentation demonstration in the notebook does not supply masks to this step.
3. Cluster the descriptors into 16 visual words using K-means with seed 42 and ten initializations. Count word assignments per image and normalize each histogram to sum to one.
4. Fit six principal components. Measure the fraction of histogram variance explained before scaling. Scale each component across the collection to the interval from zero to π for possible angle encoding. The notebook did not train a quantum classifier.

## Run and verify

Use Python 3.12. The first command checks the saved dimensions with the standard library. The other commands install the dependencies and run the tests.

```sh
python review.py
python -m pip install -r requirements.txt
python -m unittest -v
```

For an optional private run, select a folder containing only source images. Keep it outside the repository. Use at least six sufficiently varied single-frame grayscale or color images in PNG, JPEG, BMP or TIFF format. OpenCV reads them as grayscale.

```sh
python features.py /path/to/local/images
```

The command prints aggregate dimensions and retained variance. It keeps the feature vectors in memory. It fits the whole collection for descriptive analysis only. It does not load labels, train a classifier or save images.

## Evidence and limitations

The source is the original Colab notebook with the preprocessing, dense SIFT and feature inspection cells. The summary contains only recorded totals, settings, matrix shapes and the split status. The saved variance cannot be independently recalculated from dimensions alone.

The adaptation passes images directly in memory. The original saved and reloaded processed files, which can change pixel values through compression or overwrite duplicate basenames. The local version also checks for unreadable inputs and insufficient diversity. Results from a fresh run can therefore differ.

The nine tests cover aggregate consistency, grid positions, normalized bins and input handling. Separate development checks compared preprocessing and descriptors against the original functions on eight rendered panels from four pairs of notebook previews. The full pipeline also ran on those panels as a software check. The original 47-image run was not repeated.

This package excludes scans, notebook previews, individual vectors, identifiers, original paths, labels and fitted objects. It supports an exploratory feature extraction experiment only.
