# Preparing data for the loaders

Download [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) and [STURM-Flood](https://zenodo.org/records/12748983) from their maintainers. Review provider terms for imagery, labels and elevation separately. STURM-Flood also offers optical data. This code uses its radar tiles.

## Clean layout

Under each root, repeat this layout for `train`, `validation` and `test`. Each sample is a directory. All rasters in one tile must share a spatial grid.

```text
datasets/clean/
  Sen1Floods11_Clean/
    normalization.json
    train/<tile_id>/
      sentinel1.tif
      sentinel2.tif
      label.tif
      dem.tif
  STURM-FLOOD-Clean/
    train/<tile_id>/
      sentinel1.tif
      label.tif
      dem.tif
```

- **Sen1Floods11** uses 512 × 512 tiles. Supply 13 optical bands in B1 through B12 order with B8A after B8, then SAR VV and VH. The loader replaces non-finite imagery with zero before standardization. The JSON needs two objects, `means` and `stds`, each containing arrays named `S2L1C` (13 entries) and `S1GRD` (2 entries). Use the matching training statistics and nonzero standard deviations. Labels are 1 for water, 0 for background and −1 for ignored pixels.
- **STURM-Flood** uses 128 × 128 tiles with two finite radar bands. The loader preserves released order and treats positive labels as flood. All pixels are valid. Do not infer polarization identities from channel indices.
- **Terrain** requires a single-band aligned elevation raster even when the model uses imagery alone. Preserve CRS and affine metadata for slope estimation. The project documentation identifies Copernicus GLO-30 for Sen1Floods11 and SRTM for STURM-Flood.

## Historical splits and preprocessing

Historical local cleaning reports list 251/86/89 training, validation and test tiles for Sen1Floods11 and 15,117/3,243/3,242 for STURM-Flood, in the same order. Both reports were marked pending finalization. A separate 15-tile Bolivia split is outside the main comparison. The original split manifests are absent, so counts alone cannot identify which tiles belonged to each split.

The `normalization.json` structure above specifies what the Sen1Floods11 loader expects. It does not supply the original normalization values. Their provenance and the original raw-to-clean procedure are unavailable in this checkout.

Slope estimation requires the DEM coordinate reference system (CRS) and affine transform. Those fields alone cannot establish that a tile reproduces the original DEM alignment. The original alignment scripts are unavailable. For new experiments record the download revision, tile IDs, transformations and training statistics.
