# Image geolocation

Predicts where a photo was taken (latitude, longitude and an uncertainty radius).
1st place, GeoGuessr hackathon, AI Club, IIT Madras.

## Approach
- Frozen image encoders: CLIP ViT-L/14, SigLIP-2 and DINOv2-L, with per-image normalised embeddings concatenated
- 19,002 competition images plus 60,000 extra street-level images
- The world is split into 1,763 adaptive quadtree cells; the model predicts a cell, using distance-aware soft labels
- Ensemble of 5 small classification heads, with mixup and temperature scaling
- Location and radius are chosen to maximise the competition score, not just taken from the top cell

## Validation results (2,850 held-out images, grouped by location)
| | Median error |
|---|---|
| Nearest-neighbour baseline | 1845 km |
| Final model | 356 km |

Country accuracy: 66.5%. Validation reads optimistic compared with the leaderboard.

## Running it
`geolocation_ensemble.ipynb` was written for Kaggle with a Tesla T4. The data is not included; set the paths in the first code cell.

## Team
Worked on with Tanay Nasikkar and Pranav Gopi.
