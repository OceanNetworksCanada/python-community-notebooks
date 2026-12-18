# Detiding

This notebook is an introduction to detiding seafloor pressure data. It uses sensors from Folger Deep near Bamfield Marine Sciences Centre at about 100 m depth, and demos and compares several detiding methods.

1. **Butterworth filter.** A high-pass filter with a 4-hour cutoff gives the detided signal, and the matching low-pass filter gives the tide.
2. **ONC's Thomson Detided product.** ONC's own detided residuals, made with the T_Tide harmonic analysis toolbox (Pawlowicz et al., 2002).
3. **Daily averages.** A calendar-day block average and a running average over one lunar day.

The notebook also plots a Welch power spectrum showing what each method removes, letting you judge the distortions created by each method.

## How to run

- **Packages:** `onc`, `pandas`, `numpy`, `matplotlib`, `scipy`
- **ONC API token:** set the `ONC_TOKEN` environment variable, or paste your token into the setup cell where it says `'YOUR TOKEN HERE'`. You can get a token from your [Oceans 3.0 profile](https://data.oceannetworks.ca/Profile).

## Inputs and outputs

**Pulls from ONC:**
- CTD pressure at `FGPD`, resampled to 15 s (`getScalardataByLocation`)
- The Thomson Detided time series data product (`TSSTD`) from the `FGPD` bottom pressure recorder, as a `.mat` file (`orderDataProduct`)

**Creates:**
- An `./output/` folder holding the downloaded `.mat` data product
- Plots in the notebook. Nothing else is saved to disk.

## Notes

- Cna take a minute or so to run.
- The T_Tide product automatically uses about 3 months of data around your requested window to fit the tide, so it needs a period when the BPR has a long continuous record.
- None of these detiding methods are perfect. Broadly, the Butterworth filter removes everything low frequency, hiding longterm oceanographic signals, while preserving surface waves. The running average does the opposite, allowing trends over days or weeks to be tracked, but hiding weather and tsunamis. The Thomson Detided product uses the most sophisticated algorithm, and likely does the best job of preserving non-tide signals of a similar frequency to the tides, but it does not completely remove the tidal signal.
