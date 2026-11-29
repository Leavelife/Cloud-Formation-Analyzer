# Cloud Formation Analyzer

Cloud Formation Analyzer is a Streamlit application that turns **one uploaded sky image** into a **Cloud Type & Opacity Classification Map**. Its primary result assigns valid pixels to:

- **Clear Sky**
- **Thin Cloud / Translucent**
- **Thick Cloud / Opaque**

The app reports cloud-cover percentage and the class breakdown, and displays downloadable classification and image-overlay PNGs. Classification is image-based and heuristic: opacity labels describe visual appearance, not measured atmospheric optical depth or a certified meteorological product. A dataset or ground-truth mask is not needed to produce the map.

Solar and clear-sky fields are optional supporting metadata shown beside the result: clear-sky GHI, DNI, DHI, solar zenith, solar azimuth, solar elevation, and observation timestamp. They are stored for context only, do not influence class labels, and are not used for solar-panel efficiency calculations.

## Run the application

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Upload one JPG, JPEG, or PNG image, select the sky ROI, and optionally exclude non-sky pixels with a polygon. Run the opacity map. Optional solar/context values and secondary binary segmentation comparisons do not require multiple images. Analysis Mode works without annotations; Evaluation Mode is optional and requires a manually prepared, pixel-aligned mask for the same ROI.

## Primary image-processing pipeline

The classifier in `core/opacity.py` receives the RGB image and valid-sky mask. Supporting solar metadata is handled separately by `core/context.py` and is not passed into the classifier.

| Course material | Pipeline stage |
| --- | --- |
| **Chapters 1-2: Digital image fundamentals** | An RGB photograph is a sampled, quantized 2D pixel lattice, represented as `f(x, y)`. The pipeline operates on pixel neighborhoods and regions, computes luminance and color differences with arithmetic operations, and combines ROI/polygon masks with logical operations. Connected components use 8-connectivity. |
| **Chapter 3: Intensity transformations** | Luminance is computed from RGB, contrast-stretched between its valid-sky 2nd and 98th percentiles, and summarized in a histogram. |
| **Chapter 4: Spatial and frequency processing** | A spatial Gaussian filter and a Gaussian low-pass in the 2D DFT prepare color evidence. Sobel gradients and 7×7 local variance provide texture cues alongside luminance and color evidence. |
| **Chapter 9: Segmentation** | Otsu's global threshold separates cloud evidence from sky. An adaptive local threshold can retain evidence near the global boundary. A second Otsu split separates thin/translucent from thick/opaque cloud. Low-luminance, low-saturation pixels are recovered as opaque cloud when adjacent to cloud regions or supported by texture, including when their color ratio resembles clear sky. |
| **Chapter 10: Morphological processing** | Grayscale opening and connected-component filtering remove noise. Binary closing and hole filling refine the thick-cloud mask to connect cloud bases; morphological boundaries finish the map. |

The UI exposes intermediate contrast, frequency, and evidence images, the luminance histogram, class percentages, and a color overlay. Pixels excluded by the valid-sky mask are shown as dark in the classification image and are not included in class percentages.

## Secondary comparisons

The Processing and Segmentation pages retain binary comparison methods such as HSV, LAB, Otsu, ARGD, NSV, HYTA-inspired thresholding, superpixels, and adaptive fusion. These are image-processing experiments and diagnostics, not the primary cloud-type map. Warm-bright image cues and a user-marked sunlight-interference region are optional controls for those secondary methods only; they do not represent solar-position estimates and cannot change the primary class labels.

All thresholds and image-derived cues are heuristic. Results can vary with camera white balance, illumination, haze, ROI selection, and cloud appearance. Dark-cloud recovery uses local luminance, saturation, texture, and neighborhood connectivity; it cannot reliably distinguish every dark foreground object from cloud if that object is included in the sky ROI. The map should be visually checked, especially for thin cirrus, uniform overcast scenes, and images containing foreground objects.

## Tests

Run the test suite with:

```powershell
python -m pytest -q
```

The tests cover image/ROI handling, segmentation behavior, morphology, feature extraction, metadata isolation, class-map outputs, and optional single-image evaluation.
