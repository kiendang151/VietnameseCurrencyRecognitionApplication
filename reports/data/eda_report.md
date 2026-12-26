\# Dataset Exploratory Data Analysis Report



\## 1. Dataset Overview



\- Total images: 659

\- Number of classes: 9

\- Valid images with annotations: 659

\- Images with reading errors: 0

\- Each image contains one bounding box annotation.



\## 2. Class Distribution



| Class ID | Denomination (VND) | Images |

|---:|---:|---:|

| 0 | 1,000 | 62 |

| 1 | 2,000 | 75 |

| 2 | 5,000 | 84 |

| 3 | 10,000 | 84 |

| 4 | 20,000 | 84 |

| 5 | 50,000 | 111 |

| 6 | 100,000 | 50 |

| 7 | 200,000 | 55 |

| 8 | 500,000 | 54 |

| \*\*Total\*\* | | \*\*659\*\* |



\## 3. Image Resolution Distribution



| Resolution | Number of Images |

|---|---:|

| 4032 × 3024 | 242 |

| 960 × 1280 | 347 |

| 1280 × 960 | 16 |

| 3024 × 4032 | 54 |

| \*\*Total\*\* | \*\*659\*\* |



\## 4. Duplicate Image Analysis



Perceptual hash analysis detected two near-duplicate pairs:



\- `100000\_19.jpg` and `100000\_20.jpg`

\- `200000\_51.jpg` and `200000\_52.jpg`



The pairs were retained and assigned to the same split to avoid train-validation-test leakage.



\## 5. Dataset Cleaning



\- Checked image readability.

\- Checked annotation file availability.

\- Corrected the missing annotation for `001000\_34.jpg`.

\- Reviewed and corrected six annotations for the 50,000 VND class.

\- Verified image-label correspondence.



\## 6. Dataset Split



| Split | Images | Percentage |

|---|---:|---:|

| Train | 463 | 70.26% |

| Validation | 100 | 15.17% |

| Test | 96 | 14.57% |

| \*\*Total\*\* | \*\*659\*\* | \*\*100%\*\* |



\## 7. Conclusion



All 659 images were successfully checked and included in the dataset split. The dataset contains nine denomination classes and is ready for the classification data pipeline.

