# Hydrophones

`sound_downloader.py` downloads ONC hydrophone recordings listed in an annotations CSV, then cuts out each annotated sound as its own short WAV clip.

## What it's for

If you have a spreadsheet of annotated sounds (for example, marine mammal calls or vessel noise picked out of ONC hydrophone recordings), this script turns it into a folder of labelled audio clips. That's useful for building a training dataset for a classifier, or just for listening through a large set of detections.

It is built for large batches:
- It downloads several files at once and clips several files at once.
- Each source recording is downloaded only once, however many annotations it contains.
- It keeps a manifest of what has finished, so if a run is interrupted you can start it again and it picks up where it left off.

## How to run

- **Packages:** `onc`, `pandas`, `pydub`
  - On Python 3.13 or newer, also install `audioop-lts`. `pydub` depends on the `audioop` module, which was removed from the standard library in 3.13.
- **ONC API token:** set the `ONC_TOKEN` environment variable. The script creates the client as `ONC(outPath=...)` without passing a token, so it relies on the `onc` client reading `ONC_TOKEN` from the environment. If your version of `onc` doesn't do that, add `token=...` to the `ONC(...)` call in `SoundDownloader.__init__`.
- Edit the settings at the bottom of the script, then run `python sound_downloader.py`:

  ```python
  downloader = SoundDownloader(
      4,                               # download threads
      8,                               # audio clipping threads
      "downloaded_data",               # output folder
      True,                            # normalize each clip's volume
      "BarkleyCanyon_annotations.csv"  # annotations file
  )
  ```

## Inputs and outputs

**Input:** an annotations CSV. The script reads its first 9 columns, which must include:

| Column | Meaning |
|---|---|
| `Soundfile` | ONC archive file name, e.g. `DeviceCode_YYYYMMDDTHHMMSS.ssssssZ.wav` (an `-HPF` suffix is fine) |
| `Left time (sec)` | Start of the sound, in seconds from the start of the file |
| `duration (s)` | Length of the sound, in seconds |
| `Species` | Label used in the clip's file name |

`Right time (sec)`, `Top freq (Hz)` and `Bottom freq (Hz)` are also expected among those 9 columns. They get renamed but aren't used.

**Pulls from ONC:** each unique `Soundfile`, downloaded with `getFile`.

**Creates** (inside the output folder):
- The full downloaded `.wav` recordings
- `clipped/`: one clip per annotation, named `<Species>_<YYYYMMDDTHHMM>_<Left time>.wav`
- `manifest.csv`: download status of each recording
- `audio_manifest.csv`: clipping status of each recording

## Notes

- Both manifests are saved every 60 seconds and once more at the end. Files marked `False` (failed) are retried on the next run.
- The full recordings are kept after clipping, so the output folder can get large. Delete them once you have your clips if you don't need them.
- If two annotations share a species, a recording and a start time, they get the same clip name and the second overwrites the first.
- Normalizing makes clips easier to hear, but it removes the differences in loudness between them. Set `normalize` to `False` if you need the original levels.
