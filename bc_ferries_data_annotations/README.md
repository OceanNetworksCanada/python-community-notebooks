# BC Ferries data and annotations

Two notebooks for working with data from the instruments ONC operates on BC Ferries vessels.

| Notebook | What it does |
|---|---|
| `TWSB_ferry_data.ipynb` | Downloads every scalar sensor on the Tsawwassen - Swartz Bay ferry for one day. Generalizable to other routes, sesnors, and times.|
| `find_bc_ferries_annotations_good.ipynb` | Collects all Oceans 3.0 annotations on the BC Ferries devices into one CSV |

---

## `TWSB_ferry_data.ipynb`

### How to run

- **Packages:** `onc`, `pandas`, `numpy`, `matplotlib`
- **ONC API token:** must be in the `ONC_TOKEN` environment variable

### Inputs and outputs

**Pulls from ONC:** location tree, deployments, sensor lists and scalar data for a ferry route including sub-locations.

**Creates** (in the working directory):
- `TWSB_<DATE>_tidy.csv`: every sample from every sensor, with its own timestamp, QAQC flag, unit and instrument.
- `TWSB_<DATE>_combined.csv`: one row per second with every sensor merged onto the nav clock.Drops QAQC flags and reduces sample rate to 1 Hz.
- `TWSB_<DATE>_inventory.csv`: per-sensor summary (sample count, % good, min and max).

### Notes
Can take a few minutes to run.

## `find_bc_ferries_annotations_good.ipynb`

### What it's for

Finds every annotation in Oceans 3.0 attached to the devices at the BC Ferries locations, and saves them all to one CSV.

### How to run

- **Packages:** `onc`, `requests`, `pandas`
- **ONC API token:** replace `"YOUR_TOKEN_HERE"` in the client setup cell. The token is only used to look up the devices. The annotation requests themselves are sent without it.

### Inputs and outputs

**Pulls from ONC:**
- Device IDs for 14 ferry location codes (`CRQC`, `HBDB`, `NHDB`, `NHDBS`, `PMABS`, `TWDP`, `TWSB` and their sub-locations), found with `getDevices`
- Annotations for each device, from the Oceans 3.0 `AnnotationServiceV3` web service

**Creates:** `BCFerries_annotations.csv`, one row per annotation per device, with 22 columns (annotation ID, source, summary, start and end dates, lat/lon, author and so on). One annotation is often attached to several devices, so there are more utput rows than annotations.

### Notes

- Uses an API intended for the Oceans 3.0 website. This notebook will become outdated when a python API is added to request annotations, and could go out of date if the web API is updated.
- By default includes all potential annotation sources.
- Can take a couple minutes to run.
