# Dataset Card — PKLot (as used in SmartPark)

## Provenance
* **Creators:** Vision, Robotics and Imaging Lab (VRI), Federal University of Paraná (UFPR) and PUCPR, Curitiba, Brazil.
* **Paper:** Almeida et al., Expert Systems with Applications 42(11):4937–4949, 2015.
* **Licence:** Creative Commons Attribution 4.0 — free for academic and commercial use with citation.
* **Access:** official archive (UFPR) or Hugging Face mirror `Voxel51/PKLot`; Roboflow hosts a box-converted copy.

## Composition
| Lot (camera) | Spaces | Notes |
|---|---|---|
| PUCPR | 100 labelled | 10th-floor view, many small distant spaces |
| UFPR04 | 28 | 4th floor, closer view |
| UFPR05 | 45 | 5th floor, different angle — our held-out lot |

Weather: ~50% sunny, ~35% cloudy, ~15% rainy. Captures every 5 min in daylight, Sep 2012 – Apr 2013.
Fill in exact numbers from `experiments/dataset/results.json` after `prepare`.

## Preprocessing (our pipeline)
1. Parse every image/XML pair; spaces with no `occupied` attribute are labelled *unknown* and excluded from training/evaluation.
2. Remove duplicate paths; skip malformed XML files (logged).
3. Split by (lot, day): 65% / 15% / 20% of days → train / val / test, weather-stratified; every weather present in test.
4. Patches: perspective-rectify each space quadrilateral to 64×64; every 3rd frame per lot-day to cut near-duplicates; capped per split.
5. Segmentation/detection: frames resized to 640×360; polygons rasterised to background/vacant/occupied masks.
6. Time series: occupancy rate per frame; gaps > 20 min split segments; short gaps interpolated on the 5-min grid.

## Known limitations and biases
* Two campuses in one city; university parking patterns (term-time weekdays) do not represent malls, hospitals or streets.
* Daylight only — no night or snow; models must not be deployed at night without new data.
* Fixed cameras: generalisation to new viewpoints is the main risk (measured by the cross-lot test).
* Rain is under-represented (motivates the GAN study).

## Ethical notes
Images are taken from high floors; licence plates and faces are not resolvable. The system counts spaces, it does not identify vehicles or people. Deployments elsewhere must comply with local CCTV/privacy rules (e.g. India's DPDP Act 2023) and display signage.
