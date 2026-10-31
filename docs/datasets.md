# Dataset information

## Sen1Floods11

The documented configuration uses 15 input channels: 13 Sentinel-2 optical channels and 2 Sentinel-1 SAR channels. Copernicus DEM GLO-30 is used for the post-processing slope filter only; it is not a model input.

Documented split counts are 251 training, 86 validation, and 89 testing samples. These counts should still be checked against the original dataset manifests.

Dataset release/version, acquisition and band preprocessing, split protocol, image-mask pairing, nodata handling, spatial reference handling, license, and authoritative citation are **pending verification**.

## STURM-Flood

The documented configuration uses the two released channels identified as `channel_0` and `channel_1`. Their polarization identities are unknown here and are not inferred. SRTM is used only for post-processing slope filtering, not as a model input.

Documented split counts are 15,117 training, 3,243 validation, and 3,242 testing samples. These counts should still be checked against the original dataset manifests.

Dataset release/version, channel value handling, split protocol, image-mask pairing, nodata handling, spatial reference handling, license, and authoritative citation are **pending verification**.

## Data handling

Do not commit dataset imagery, masks, DEM tiles, or derived large artifacts. Keep data access and licensing compliant with the dataset providers' terms. Add precise citations and access instructions only after verifying the original sources.

## Pending verification checklist

- Dataset versions and provenance.
- Train/validation/test split identifiers and any event-level grouping.
- Image and mask shape, resolution, CRS, and alignment procedure.
- Input scaling, nodata policy, and target encoding.
- Data license and required attribution.
