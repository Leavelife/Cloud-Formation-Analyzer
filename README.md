# Cloud Formation Analyzer

Cloud Formation Analyzer is a Streamlit/OpenCV application for classical segmentation of candidate cloud pixels in sky photographs, with a separate solar-parameter page for solar position and clear-sky reference modeling. Cloud coverage is an image estimate; clear-sky irradiance is modeled reference data, not a measurement.

## Technical audit

- The input path loads PIL images as RGB; OpenCV transforms use `COLOR_RGB2HSV` / `COLOR_RGB2LAB`. No current RGB/BGR mismatch was found.
- ROI validation clamps coordinates to image bounds, then crops before feature extraction. Polygon validity is applied inside that crop.
- The previous principal failure was the fixed HSV range: color/brightness limits do not model changing illumination, so bright warm sky can resemble cloud and dark/thin cloud can be omitted.
- Gaussian blur and opening/closing can suppress narrow cloud boundaries, depending on kernel size. The adaptive workflow defaults to no morphology and exposes refinement controls.
- Coverage now divides final cloud pixels by the count of valid ROI/polygon pixels.
- Ground-truth masks must exactly match the ROI shape. Evaluation excludes invalid polygon pixels; it does not resize or align annotations.

## Install and run
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Workflow
1. **Overview:** project and process summary. Use the language toggle at the top to switch between English and Bahasa Indonesia; the page selector stays in sync with the selected language.
2. **Image Input:** upload a JPG/JPEG/PNG, set the rectangular ROI, and optionally enter polygon points.
3. **Processing:** set algorithm thresholds and weights, optionally mark a sunlight-interference rectangle in ROI-local coordinates, then run all methods on the same ROI.
4. **Segmentation:** compare individual outputs with the all-method consensus, structure-aware baseline, thin-cloud candidates, dark-cloud candidates, adaptive fusion, and ambiguous regions.
5. **Analysis:** use Analysis Mode immediately for selected-method coverage, visual comparisons, feature observations, and ambiguity; switch to Evaluation Mode to score every compatible method against a matching ground-truth mask.
6. **Solar Analysis:** configure a location and time range to calculate solar position and Ineichen clear-sky GHI, DNI, and DHI; inspect charts and download results as CSV.
7. **Cloud-Solar Feature Analysis:** select the EXIF capture time or enter the image observation date/time, then integrate the current segmentation descriptors with pvlib at that exact instant and export the observation record as CSV.
8. **Solar Irradiance Estimation:** view the transparent coverage baseline, or upload paired CFA/pvlib records with measured GHI labels to train and chronologically evaluate a regression model.

The Analysis page also provides a short plain-language summary of the detected cloud and sky percentages. These values describe the selected part of the photograph and are estimates, not an official weather measurement or forecast.

## Status project saat ini

Bagian ini merangkum implementasi yang ada di aplikasi saat ini, bukan rencana fitur.

### Fitur yang sudah tersedia

- **Input dan ROI:** unggah JPG/JPEG/PNG, atur ROI persegi panjang, dan opsional masukkan poligon untuk mengecualikan area non-sky. File diproses sebagai RGB. Waktu EXIF dipakai jika tersedia; jika tidak, waktu observasi harus dimasukkan pada Cloud-Solar Feature Analysis.
- **Segmentasi awan:** pipeline mempertahankan mask per metode dan valid mask ROI. Metode yang tersedia meliputi HSV, LAB, Otsu, ARGD, NSV, HYTA-inspired, Superpixel, Texture + SLIC, Structure-aware, Thin-cloud enhancement, Dark-cloud enhancement, Adaptive fusion, Hybrid, dan Consensus. Output tetap berupa kandidat awan berbasis computer vision klasik, bukan label meteorologi.
- **Analisis cloud:** hitung cloud/sky coverage dan pixel di valid ROI; ringkas warna/brightness, tekstur, kandidat tipis/gelap, distribusi spasial, connected regions, dan ambiguity jika metode menyediakan score/map-nya.
- **Evaluasi segmentasi:** opsional unggah mask anotasi cloud yang cocok dan berukuran sama dengan ROI. Dashboard menghitung IoU, precision, recall, F1, accuracy, serta confusion counts untuk satu gambar tersebut.
- **Solar Analysis:** pvlib menghitung posisi matahari dan referensi clear-sky irradiance pada rentang waktu yang dipilih, dengan tabel, grafik, dan CSV.
- **Feature integration dan estimasi:** Cloud-Solar Feature Analysis membentuk satu record per gambar pada timestamp yang sama untuk fitur awan dan pvlib. Solar Irradiance Estimation memakai record tersebut untuk baseline coverage atau model ridge opsional jika pengguna menyediakan dataset berlabel.

### Fitur awan dan parameter segmentasi

Di Processing, **Automatic baseline** memakai Adaptive fusion. Pilihan **Manual experiment** memungkinkan pengguna memilih metode akhir dan mengubah parameter. Parameter penting dan nilai awal yang digunakan meliputi:

| Kelompok | Parameter | Nilai awal / arti |
|---|---|---|
| HSV | Hue, saturation, value | H 0–180, S 0–85, V 150–255; ambang kandidat berbasis warna/kecerahan. |
| LAB | Minimum L, maksimum chroma | L ≥170 dan chroma ≤28. |
| ARGD / NSV | ARGD k 0.9, sunlight k 0.6, ARGD threshold −0.15; NSV threshold −0.3 | Bobot/ambang fitur warna. |
| HYTA-inspired | Fixed threshold 0.0, std boundary 0.12 | Menentukan ambang fitur normalized blue/red. |
| Superpixel | SLIC, 400 region, compactness 10 | Pembagian ROI untuk keputusan regional; Watershed dapat dipilih eksplisit. |
| Structure-aware | Bobot ARGD/NSV/ratio/texture 0.30/0.25/0.25/0.20; threshold 0.55 | Bukti heuristik per region; continuity margin 0.12 dan bonus 0.08. |
| Texture | Window 9 px, entropy bins 16, adaptive threshold scale 0.25 | Mengatur skala local standard deviation, entropy, gradient, dan dukungan kontras lokal. |
| Thin candidates | Contrast threshold 0.20, score threshold 0.48, color floor 0.28 | Ambang kandidat berbasis kontras, warna, tekstur, dan dukungan baseline. |
| Dark candidates | Region threshold 0.48, saturation ceiling 0.48, texture floor 0.16, continuity bonus 0.10 | Kandidat memerlukan dukungan tekstur/struktur atau kedekatan ke awan baseline; bukan sekadar piksel gelap. |
| Adaptive fusion | Baseline/thin/dark weights 0.45/0.55/0.45; fusion threshold 0.52 | Skor kandidat tambahan digabung dengan mask Structure-aware. |
| Refinement | Automatic: blur 1, morphology None | Manual mode menyediakan blur, morphology, kernel, erosion, dan dilation. |

Angka di atas adalah default eksperimen, bukan ambang universal yang telah divalidasi. ROI/poligon menentukan piksel valid; pixel di luar valid mask tidak masuk denominator.

Feature analysis menghasilkan:

- `cloud_coverage_ratio = cloud pixels / valid pixels`; persentase coverage = rasio × 100, sedangkan sky coverage = sky pixels / valid pixels × 100.
- Jumlah cloud, sky, total valid pixels, mean grayscale cloud (skala 0–255), serta mean brightness yang tersedia (skala 0–1).
- Rasio, pixel count, jumlah connected regions, dan luas pixel kandidat thin/dark dari mask enhancement yang ada.
- Local contrast, local standard deviation, entropy, gradient, centroid ROI-local, distribusi kiri/kanan dan atas/bawah, serta coverage grid 3×3. Rasio grid dihitung per valid pixel di sel tersebut; sel kosong tidak diberi angka buatan.
- Ambiguity count/ratio hanya jika metode yang dipilih menyediakan score dan ambiguity map yang sesuai dimensi.

Rasio kandidat thin/dark adalah indikator visual heuristik. Fitur tersebut tidak mengukur ketebalan awan, transmittance, optical depth, atau genus awan.

### Parameter analisis solar dan estimasi irradiance

**Solar Analysis** menerima latitude, longitude, altitude, timezone IANA, tanggal observasi, jam mulai/selesai, dan interval. Default lokasi Malang: latitude −7.9666°, longitude 112.6326°, altitude 500 m, timezone `Asia/Jakarta`. Default rentang hari adalah 06:00–18:00 dengan interval 15 menit; opsi interval yang tersedia 5, 15, 30 menit, dan 1 jam. Hasilnya mencakup apparent zenith, solar zenith, azimuth, elevation, serta pvlib Ineichen clear-sky GHI/DNI/DHI. Nilai clear-sky saat apparent sun di bawah horizon diset ke nol. Nilai tersebut bukan pengukuran aktual.

Pada **Cloud-Solar Feature Analysis**, lokasi dan timestamp dipakai untuk menghitung ulang solar parameters tepat pada waktu gambar. Jika tidak ada waktu EXIF, pengguna memasukkan tanggal dan waktu lokal; aplikasi tidak menganggap waktu saat ini sebagai waktu gambar. Record CSV menyimpan satu baris per gambar dan mempertahankan timestamp, lokasi, fitur awan, serta parameter solar.

Pada **Solar Irradiance Estimation**:

- Baseline menggunakan `GHI_estimated = GHI_clear × (1 − attenuation_strength × CCR)`. Parameter `attenuation_strength` dapat diatur 0–1 dan default 1. Ini asumsi baseline transparan, bukan koefisien terkalibrasi; ia mengasumsikan atenuasi seragam, tidak memakai semua fitur awan, dan tidak merepresentasikan cloud-edge enhancement.
- Estimasi tidak tersedia saat matahari di bawah horizon, elevation <3°, atau clear-sky GHI ≤20 W/m².
- Mode ridge opsional memerlukan kolom label pengukuran `actual_ghi_w_m2`. Target model adalah `Kc = actual_ghi_w_m2 / clear_sky_ghi`, lalu GHI dihitung dari clear-sky GHI × predicted Kc. Prediksi dibatasi agar tidak negatif, tetapi tidak dibatasi maksimum 1.
- Training mengecualikan sampel malam/low-sun/tidak valid, memakai split kronologis berkelompok menurut hari dan `sequence_id` jika tersedia, dan hanya mempelajari imputasi/scaling dari data training. Held-out metrics yang tersedia adalah MAE, RMSE, MAPE (target ≥20 W/m²), dan R² jika dapat dihitung.

Belum ada dataset berpasangan gambar/fitur CFA dan pengukuran GHI di project ini. Jadi saat ini tidak ada model irradiance yang terlatih dan tidak ada hasil akurasi irradiance yang dapat dilaporkan.

### Bagian yang belum terhubung / batas alur saat ini

1. **Solar Analysis terpisah dari record gambar.** Halaman Solar Analysis menghitung rentang waktu dan menyimpan tabelnya di session state/CSV. Cloud-Solar Feature Analysis tidak mengambil baris terpilih dari tabel itu; ia menghitung solar parameters sendiri dari timestamp gambar/manual dan lokasi yang dimasukkan di halaman tersebut. Karena itu, CSV Solar Analysis tidak otomatis menjadi input estimator.
2. **Pemilihan metode Analysis tidak mengubah metode record terintegrasi.** Analysis dashboard dapat memilih metode untuk ringkasan/ground-truth evaluation, tetapi Cloud-Solar Feature Analysis memakai `selected_method` dari hasil Processing. Untuk memakai metode lain di record dan estimasi, pilih metode akhir di Processing (Manual experiment), jalankan ulang processing, lalu buat ulang record fitur.
3. **Penanda area matahari tidak dihubungkan ke posisi pvlib.** Rectangle sunlight-interference di Processing adalah koordinat ROI yang ditandai pengguna; warm-bright cue juga berasal dari citra. Keduanya tidak otomatis memakai solar azimuth/elevation untuk mencari posisi matahari di gambar.
4. **Tidak ada alur batch atau penyimpanan dataset terpusat.** Record fitur diekspor satu gambar per CSV. Penggabungan banyak observasi dan penyelarasan dengan sensor dilakukan di luar aplikasi sebelum CSV berlabel diunggah untuk training.
5. **Model dan hasil evaluasi hidup di session aplikasi.** Model ridge hanya dapat dipakai setelah dataset berlabel diunggah dan dilatih pada session tersebut. Tidak ada model terlatih/berkas model bawaan, database observasi, atau persistensi lintas session.
6. **Evaluasi cloud dan irradiance adalah dua proses terpisah.** Evaluasi cloud membutuhkan mask anotasi pixel-level; evaluasi irradiance membutuhkan pengukuran GHI tersinkron pada CSV. Salah satunya tidak menggantikan yang lain.
7. **Estimasi baseline bukan hasil sensor atau model teruji.** Coverage saja tidak menentukan irradiance; thin/dark candidates bukan pengukuran sifat fisik awan. Tanpa dataset pengukuran yang representatif, akurasi estimasi irradiance belum diketahui.

## Solar parameter calculation
The Solar Analysis page defaults to Malang, East Java (latitude −7.9666°, longitude 112.6326°, altitude 500 m, timezone `Asia/Jakarta`). It uses pvlib solar-position calculations and `Location.get_clearsky(..., model="ineichen")`. Irradiance is set to zero when the apparent sun is below the horizon. These outputs are modeled clear-sky references—not measured, cloud-adjusted irradiance or estimated PV output. Cloud features are not used in this module.

## Cloud-Solar feature records
Cloud-Solar Feature Analysis reuses the selected CFA mask, valid ROI mask, thin/dark candidate maps, and existing brightness/texture maps. Counts and coverage exclude invalid ROI/polygon pixels; cloud coverage ratio is `cloud pixels / valid pixels`, cloud percentage is that ratio × 100, and sky percentage is `sky pixels / valid pixels × 100`. Candidate ratios are candidate pixels / valid pixels. Candidate areas and connected-component areas are in image pixels, not physical units.

Mean cloud grayscale uses the RGB-to-gray image scale 0–255. Mean cloud brightness uses the existing normalized luminance map (0–1). Local contrast, local standard deviation, entropy, and Sobel gradient summaries are image descriptors from the CFA texture maps; the cloud centroid uses ROI-local pixel coordinates with origin at the top-left. The 3×3 occupancy values are cloud / valid pixels per cell; cells with no valid pixels are null. Thin/dark candidates are outputs from the existing heuristic enhancement masks, not physical measurements or cloud-genus classifications. Dark candidates use the existing structure/texture-supported detection and are not inferred from darkness alone.

An EXIF capture time is used when available. EXIF times without an offset and manually entered times are interpreted as local wall time in the selected IANA timezone; offset-aware EXIF times are converted to the location timezone. Missing EXIF time requires explicit date and time entry. Solar position and clear-sky values are calculated at this same instant, and record creation rejects a mismatched solar timestamp. The CSV schema is a fixed one-row-per-image observation layout and can be concatenated across observations for later analysis. Missing feature values are blank CSV fields.

Thin-cloud candidate ratio is not transmittance; dark-cloud candidate ratio is not optical depth; cloud coverage is not optical thickness. Clear-sky GHI/DNI/DHI are modeled references, not actual irradiance. This workflow does not derive actual GHI from cloud coverage and does not estimate PV output.

## Solar irradiance estimation
The Solar Irradiance Estimation page defaults to the explicit, preliminary baseline:

`GHI_estimated = GHI_clear × (1 − attenuation_strength × cloud_coverage_ratio)`

The default attenuation strength is 1, reproducing the requested `GHI_clear × (1 − CCR)` reference. Its slider changes a documented sensitivity assumption; it is not fitted to data. This baseline does not use thin/dark descriptors or solar position beyond low-sun eligibility, assumes uniform cloud attenuation, cannot model cloud-edge enhancement, and is not an accuracy claim or irradiance measurement.

The optional data-driven mode fits a ridge regression to clear-sky index:

`Kc = actual_ghi_w_m2 / clear_sky_ghi`

`GHI_estimated = GHI_clear × max(0, predicted_Kc)`

The prediction is not capped at 1, so estimates above the clear-sky reference remain possible. Features include cloud coverage, thin/dark candidate ratios, mean brightness, ambiguity ratio, normalized centroid, 3×3 cloud occupancy, encoded solar position, clear-sky GHI/DNI/DHI, and local observation time. Missing values are median-imputed from training rows only. Missing training columns that are unavailable for every training sample are omitted. These are learned regression parameters, not manually assigned physical attenuation coefficients.

To train, upload an integrated-observation CSV from Cloud-Solar Feature Analysis with an added numeric `actual_ghi_w_m2` column (measured reference GHI in W/m²). Include timezone-aware/local `timestamp` and all six solar columns (`solar_zenith`, `solar_azimuth`, `solar_elevation`, `clear_sky_ghi`, `clear_sky_dni`, `clear_sky_dhi`). Night, very-low-sun, invalid-solar, and invalid-target samples are excluded. At least three valid daytime samples across two independent local observation days/sequences are required. The split holds out later grouped dates; if `sequence_id` is supplied, rows sharing a day or sequence stay together. The split is not shuffled, and imputation/scaling are fitted on training data only. Training is performed only after an actual labeled CSV is uploaded; no sample or synthetic labels are shipped with CFA.

Held-out evaluation reports MAE, RMSE, MAPE (only targets ≥20 W/m²), and R² when mathematically defined, plus actual-vs-estimated, residual, and scatter views. The coverage baseline is compared on held-out rows where its required cloud coverage is present. If no labeled dataset has been supplied, only the baseline estimate is shown and quantitative accuracy is explicitly unvalidated.

Nighttime, solar elevation below 3°, or clear-sky GHI ≤20 W/m² returns an unavailable estimate rather than an unstable near-zero correction factor. Clear-sky irradiance and CFA cloud masks both have model and image-analysis limitations; trained model performance depends on camera, location, timestamp synchronization, sensor quality, and dataset representativeness. This project contains no paired reference dataset, so no trained model or measured accuracy result is included.

## Methods

### Baselines: HSV, LAB, Otsu
- **HSV** is the original configurable color threshold baseline. OpenCV hue is 0–180; saturation and value are 0–255.
- **LAB** selects configurable lightness and chroma ranges.
- **Otsu** selects a global grayscale brightness threshold. It is included as a baseline, not described as HYTA.

### Consensus
**Consensus** combines the refined masks from every available segmentation method with a strict pixelwise majority vote. This minimizes disagreement with the set of input masks at each pixel; it is a consensus result, not a ground-truth accuracy guarantee. Near-tie pixels are shown separately in the comparison view.

### ARGD
ARGD uses normalized RGB channels and floating-point arithmetic:

`ARGD = k * R - G`

The base `k` and alternate sunlight-region `k` can be adjusted. A marked ROI-local rectangle is user input; CFA does not infer a sun location or solar angle. Image-derived brightness/warmth cues are diagnostics, not solar-position estimates.

### NSV
NSV is computed after RGB-to-HSV conversion with normalized saturation/value channels:

`NSV = (S - V) / (S + V + epsilon)`

`S` and `V` are scaled to [0,1]. Epsilon makes black pixels finite. Lower feature values are cloud candidates in this implementation. The threshold is user-adjustable. See Jayadevan et al., DOI [10.1175/JTECH-D-14-00053.1](https://doi.org/10.1175/JTECH-D-14-00053.1).

### HYTA-inspired normalized blue/red ratio
The feature is computed from normalized RGB:

`NBR = (B - R) / (B + R + epsilon)`

The histogram is returned with its standard deviation. Modality selection is an explicit, configurable standard-deviation boundary: lower dispersion uses a fixed threshold; higher dispersion uses iterative Li-style minimum-cross-entropy thresholding. This is a transparent HYTA-inspired implementation, not a reproduction of the paper's exact parameterization or benchmark. See Li et al., DOI [10.1175/JTECH-D-11-00009.1](https://doi.org/10.1175/JTECH-D-11-00009.1).

### Superpixel-local threshold and structure-aware segmentation
The project installs `opencv-contrib-python-headless` so OpenCV `ximgproc` SLIC is available. SLIC count and compactness are adjustable. Watershed is an explicit alternative and its diagnostics are labeled accordingly; it is never reported as SLIC.

The **Texture + SLIC** and **Structure-aware** methods extract RGB, HSV, ARGD, NSV, normalized blue/red ratio, local standard deviation, local entropy, and gradient magnitude. NSV retains the research feature definition used by this project:

`NSV = (S - V) / (S + V + epsilon)`

Here, S and V are normalized to [0,1], with a small positive epsilon for numerical stability. The three texture maps are robustly scaled using valid-ROI percentiles, then combined with threshold-relative color evidence using configurable weights. Each SLIC region is classified from its mean evidence, not from independent pixel decisions. The **Structure-aware** method additionally gives a bounded bonus to near-threshold neighboring regions only when their texture evidence supports continuity; this is intended to retain shadowed portions without treating every connected region as cloud.

Structure-aware and adaptive-fusion processing also suppresses local saturated green/yellow-green vegetation cues, with only a narrow two-pixel margin around them. The exclusion is pixel-based rather than a whole-SLIC-region veto, so nearby neutral-gray cloud evidence is retained. It can still omit unusually green-tinted cloud pixels; the ROI/polygon should be used to exclude visible ground.

The optional warm-bright / user-marked sunlight penalty is applied at region level. It is an experiment control, not a solar detector. The configurable classification threshold is an evidence-score cutoff; scores and ambiguous masks are heuristic and are not calibrated probabilities. Changing texture window size affects the scale of detected variation; increasing the classification threshold or reducing continuity favors fewer selected regions.

The original NSV-local threshold method remains available as **Superpixel**. It uses each region's NSV median/MAD and a conservative candidate ceiling.

### Thin- and dark-cloud enhancement
The enhancement stage reuses the pipeline's SLIC labels and existing color/texture maps. Local contrast adds a signed gray-level residual, a contrast normalized by local standard deviation, and a local adaptive threshold (`local mean + scale × local standard deviation`). Thin-cloud candidates must combine positive local contrast with cloud-like NSV/blue-red evidence and regional texture or baseline support; ordinary contrast variation alone is not selected. Candidate decisions remain pixel-level inside supported regions so thin filaments are not reduced to one whole-superpixel label.

Dark-cloud candidates combine low-saturation/neutral color evidence with local standard deviation, entropy, gradient/edge evidence, and negative local contrast. A region must have texture/edge evidence or be adjacent to an existing baseline cloud region. Thus a uniform dark blue sky region is not selected merely because it is dark, and a neutral dark region without structural or neighboring evidence is rejected.

**Adaptive fusion** preserves the structure-aware baseline and HSV detections, except where the explicit vegetation exclusion above applies. The HSV mask retains image-specific color-threshold detections; additional enhancement candidates are blended by their configured weights. A dark-cloud candidate that passes its own regional dark-cloud threshold can be added independently, avoiding dilution by a weak baseline score. Enhancement outputs bypass morphological opening so filament candidates are not erased by post-processing; the baseline continues to use the configured refinement operation.

These are classical, image-only heuristics. Scores and ambiguous maps are not calibrated probabilities. Texture-free cloud interiors, transparent cirrus that has no measurable local contrast, and a uniformly dark overcast image with no visible boundary may remain indistinguishable from clear sky.

### Legacy hybrid score and ambiguity
The hybrid combines threshold-relative ARGD, NSV, normalized blue/red, and local-region evidence into a weighted score. It does not OR the masks together. Configurable weights are normalized by their sum. Texture can provide limited supporting evidence. Warm-bright and user-marked sunlight regions can reduce the score by a configurable penalty. Pixels near the decision boundary are shown in an ambiguity map; this does not assert that they are cloud or non-cloud with certainty.

The hybrid weighting, warm-sky cue, dispersion boundary, and thresholds are experimental controls, not validated universal parameters. Illumination changes and RGB-only ambiguity remain limitations.

### Texture
Optional evidence maps include local grayscale standard deviation, local entropy, and gradient magnitude. Texture is supporting evidence only; smooth cloud and thin cirrus can have low texture.

## ROI and coverage
The rectangular ROI preserves source aspect ratio and excludes pixels outside the crop. A full-image-coordinate polygon can further exclude non-sky areas inside it. A rectangle alone does not remove every building, tree, horizon, or glare region; inspect the preview and mask.

`Cloud coverage (%) = final cloud pixels / valid sky pixels * 100`

Pixels outside the valid-sky mask are excluded. The reported coverage is an estimate based on this image and selected thresholds.

## Evaluation workflow
**Analysis Mode** works without a ground truth. It reports cloud/sky coverage and counts only inside valid ROI pixels, lets you select a result, compares all compatible methods, and summarizes extracted brightness, RGB/HSV, texture, gradient, spatial distribution, connected regions, candidate masks, and ambiguity. Coverage is not an accuracy measure. The no-ground-truth recommendation intentionally abstains because heuristic internal scores cannot establish which method is more accurate.

**Evaluation Mode** requires a manually annotated mask for the same image and exact ROI. Confirm image correspondence and alignment before scoring. White (255) means cloud; black (0) means non-cloud. Dimensions must exactly match; CFA does not resize or prove alignment. It computes IoU, precision, recall, F1, accuracy, and TP/FP/FN/TN for every available compatible method, excluding invalid polygon pixels. All methods use the same annotation and valid-pixel mask. Methods can be ranked by a selected metric, with F1 as the default. This is a result for the current image only, not a dataset-wide winner. Separate thin/dark scores require separate region-specific annotations; without them, those results are visual observations only.

Choose the condition (clear blue, midday cloud, warm clear, golden-hour cloud, sunset cloud, haze, cirrus, or strong sunlight) and add results to the session evaluation log. The log can be downloaded as CSV. Use the same image/ROI and reference for method comparisons. The log is held in Streamlit session state; export it before ending the session to retain it.

No sample benchmark dataset or annotations are included. Therefore no real-world method comparison or accuracy improvement is claimed. Synthetic tests validate numerical behavior and accounting only.

## Research references
- Li et al. (2019), sunlight-interference reduction, DOI [10.3390/atmos10110640](https://doi.org/10.3390/atmos10110640).
- Jayadevan et al. (2015), NSV feature, DOI [10.1175/JTECH-D-14-00053.1](https://doi.org/10.1175/JTECH-D-14-00053.1).
- Li et al. (2011), HYTA, DOI [10.1175/JTECH-D-11-00009.1](https://doi.org/10.1175/JTECH-D-11-00009.1).
- Niu et al. (2024), clear-sky library and superpixel local threshold, DOI [10.1016/j.renene.2024.120452](https://doi.org/10.1016/j.renene.2024.120452).
- Hasenbalg et al. (2020), algorithm benchmarking, DOI [10.1016/j.solener.2020.02.042](https://doi.org/10.1016/j.solener.2020.02.042).

These are methodological references only. CFA does not reproduce their datasets, exact experimental setup, or reported performance.

## Tests
Run the synthetic suite:
```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
