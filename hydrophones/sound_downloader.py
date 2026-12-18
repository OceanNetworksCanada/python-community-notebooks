from onc import ONC
import pandas as pd
from pydub import AudioSegment, effects
import os
import concurrent.futures
import time
import timeit
from pathlib import Path
import threading

class SoundDownloader:
    """ This class manages a multithreaded download of sounds from ONC's API
    with optional normalizations. It has a manifest which allows it to be interrupted and rerun without duplicating work."""
    def __init__(self, dl_workers, audio_workers, outpath, normalize, annotations_file):
        self.dl_workers = dl_workers
        self.audio_workers = audio_workers
        self.manifest_cols = ["Soundfile", "status"]

        self.raw_outpath = outpath
        self.manifest_path = Path(self.raw_outpath)/"manifest.csv"
        self.audio_manifest_path = Path(self.raw_outpath)/"audio_manifest.csv"
        self.clipped_outpath = Path(self.raw_outpath)/"clipped"

        # Ensure output directories exist
        os.makedirs(self.raw_outpath, exist_ok=True)
        os.makedirs(self.clipped_outpath, exist_ok=True)

        self.normalize = normalize
        self.manifest_lock = threading.Lock()
        self.audio_manifest_lock = threading.Lock()

        self.manifest = self.load_or_init_manifest()
        self.audio_manifest = None

        self.client = ONC(outPath=self.raw_outpath)
        
        # Events to manage background savers safely across phases
        self.closing_downloads = threading.Event()
        self.closing_audio = threading.Event()

        # read and prepare dataframe
        print("Reading and preparing dataframe...")
        self.annotations = pd.read_csv(annotations_file, usecols=(0, 1, 2, 3, 4, 5, 6, 7, 8))
        self.annotations.rename(columns={'Left time (sec)': 'Left_Time', 'Right time (sec)': 'Right_Time', 'duration (s)': 'Duration', 'Top freq (Hz)': 'Top_freq', 'Bottom freq (Hz)': 'Bottom_freq'}, inplace=True)
        self.annotations = self._add_timestamp_column(self.annotations)
    
    def _add_timestamp_column(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extracts the date and time down to the minute from the Soundfile name.
        Expected input format: DeviceCode_YYYYMMDDTHHMMSS.ssssssZ[-HPF].wav
        Output format in 'ts' column: YYYYMMDDTHHMM
        """
        # Extracts the 13-character string matching YYYYMMDDTHHMM right after the first underscore
        df['ts'] = df['Soundfile'].str.extract(r'_(\d{8}T\d{4})')
        return df
    
    def load_or_init_manifest(self) -> list:
        if self.manifest_path.exists():
            df = pd.read_csv(self.manifest_path)
            for col in self.manifest_cols:
                if col not in df.columns:
                    df[col] = pd.NA
            manifest_df = df[self.manifest_cols]
            print(f"Loaded {len(manifest_df)} rows from {self.manifest_path}")
        else:
            manifest_df = pd.DataFrame(columns=self.manifest_cols)
            print(f"Initialized empty manifest")
        return [manifest_df]
    
    def load_init_audio_manifest(self) -> list:
        if self.audio_manifest_path.exists():
            df = pd.read_csv(self.audio_manifest_path)
            for col in self.manifest_cols:
                if col not in df.columns:
                    df[col] = pd.NA
            manifest_df = df[self.manifest_cols]
            print(f"Loaded {len(manifest_df)} rows from {self.audio_manifest_path}")
        else:
            manifest_df = pd.DataFrame(columns=self.manifest_cols)
            print(f"Initialized empty audio manifest")
        return [manifest_df]

    def write_manifest(self) -> None:
        with self.manifest_lock:
            self.manifest = [pd.concat(self.manifest, ignore_index=True)]
            self.manifest[0].to_csv(self.manifest_path, index=False)
        print(f"Saved manifest → {self.manifest_path} ({len(self.manifest[0])} rows)")

    def write_audio_manifest(self) -> None:
        """Persist the audio manifest DataFrame to CSV in a thread-safe way."""
        with self.audio_manifest_lock:
            self.audio_manifest = [pd.concat(self.audio_manifest, ignore_index=True)]
            self.audio_manifest[0].to_csv(self.audio_manifest_path, index=False)
        print(f"Saved audio manifest → {self.audio_manifest_path} ({len(self.audio_manifest[0])} rows)")

    def periodic_manifest_save(self, interval: int = 60) -> None:
        while not self.closing_downloads.is_set():
            time.sleep(interval)
            self.write_manifest()
        print('Download saver closing')

    def periodic_audio_manifest_save(self, interval: int = 60) -> None:
        """Background thread that checkpoints the audio manifest to disk."""
        while not self.closing_audio.is_set():
            time.sleep(interval)
            self.write_audio_manifest()
        print('Audio saver closing')

    def download_file(self, filename):
        try:
            res = self.client.getFile(filename)
            if res['status'] and res['status'] == 'completed':
                success = True
            else:
                success = False
        except (OSError, ConnectionError, RuntimeError) as exc:
            print(f"Failed to download {filename}: {exc}")
            success = False

        with self.manifest_lock:
            if self.manifest[0].shape[0] > 0 and filename in self.manifest[0]['Soundfile'].values:
                self.manifest[0].loc[self.manifest[0]['Soundfile']==filename, 'status'] = success
            else:
                mydict = {'Soundfile': [filename], 'status': [success]}
                new_row = pd.DataFrame(mydict)
                self.manifest.append(new_row)

    def process_file_batch(self, soundfile, group_df):
        """Worker function to read one file into memory and slice all segments from it."""
        success = False
        try:
            input_filepath = os.path.join(self.raw_outpath, soundfile)
            
            # Check if the file actually downloaded successfully
            if not os.path.exists(input_filepath):
                print(f"Warning: {input_filepath} not found. Skipping {len(group_df)} segments.")
            else:
                # Load the file ONCE into memory
                full_audio = AudioSegment.from_file(input_filepath, format='wav')
                
                # Iterate through all the annotations for this specific file
                for _, row in group_df.iterrows():
                    
                    # pydub slicing natively works in milliseconds
                    start_ms = int(row.Left_Time * 1000)
                    duration_ms = int(row.Duration * 1000)
                    end_ms = start_ms + duration_ms
                    
                    # Slice the in-memory audio object
                    segment = full_audio[start_ms:end_ms]
                    
                    if self.normalize:
                        segment = effects.normalize(segment)  
                    
                    # Clean the species string for safe file naming
                    safe_species = str(row.Species).replace(' | ', '_').replace('|', '_').replace(' ', '_')
                    
                    # Export the individual clip
                    output_filepath = os.path.join(self.clipped_outpath, f"{safe_species}_{row.ts}_{row.Left_Time}.wav")
                    segment.export(output_filepath, format='wav')
                    
                success = True

        except Exception as e:
            print(f"Error processing {soundfile}: {e}")
            success = False

        # Update the audio manifest
        with self.audio_manifest_lock:
            if self.audio_manifest[0].shape[0] > 0 and soundfile in self.audio_manifest[0]['Soundfile'].values:
                self.audio_manifest[0].loc[self.audio_manifest[0]['Soundfile']==soundfile, 'status'] = success
            else:
                new_row = pd.DataFrame({'Soundfile': [soundfile], 'status': [success]})
                self.audio_manifest.append(new_row)

        return success

    def run(self):
        # uniquing annotations
        unique_segments = self.annotations['Soundfile'].drop_duplicates()

        # merge for downloads
        merged_unique = pd.merge(unique_segments, self.manifest[0], how='left', on=['Soundfile'])
        files_to_download = merged_unique[(merged_unique['status'].isna()) | (merged_unique['status'] == False)]

        print(f"\nStarting downloads with {self.dl_workers} threads...")
        saver = threading.Thread(target = self.periodic_manifest_save, args=(60,))
        saver.start()

        start_dl = timeit.default_timer()

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.dl_workers) as executor:
            download_futures = [
                executor.submit(self.download_file, row['Soundfile']) 
                for index, row in files_to_download.iterrows() 
            ]
            
            completed_downloads = 0
            for future in concurrent.futures.as_completed(download_futures):
                completed_downloads += 1
                if completed_downloads % 10 == 0:
                    print(f"Downloaded {completed_downloads} / {len(files_to_download)} unique files")

        end_dl = timeit.default_timer()
        print("All downloads finished!")
        self.closing_downloads.set()
        saver.join() # Wait for final download save
        self.write_manifest() # Ensure the final state is flushed to disk

        dl_time = end_dl - start_dl
        print(f"Downloads took {dl_time:.2f}s with {self.dl_workers} threads")

        # ==========================================
        # AUDIO CLIPPING PHASE
        # ==========================================

        # Get audio clipping manifest
        self.audio_manifest = self.load_init_audio_manifest()

        # Prepare df of files that need clipping
        merged_audio = pd.merge(unique_segments, self.audio_manifest[0], how='left', on=['Soundfile'])
        files_to_clip = merged_audio[(merged_audio['status'].isna()) | (merged_audio['status'] == False)]
        
        # Get the portion of annotations that corresponds to those files
        annotations_to_clip = self.annotations[self.annotations['Soundfile'].isin(files_to_clip['Soundfile'])]
        
        # Group the annotations by filename
        grouped_annotations = annotations_to_clip.groupby('Soundfile')

        print(f"\nStarting audio processing with {self.audio_workers} threads...")
        
        # Start clipping manifest save thread
        audio_saver = threading.Thread(target=self.periodic_audio_manifest_save, args=(60,))
        audio_saver.start()

        start_audio = timeit.default_timer()

        # Start threadpool for audio clipping
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.audio_workers) as executor:
            audio_futures = [
                executor.submit(self.process_file_batch, filename, group_df)
                for filename, group_df in grouped_annotations
            ]

            completed_audio = 0
            for future in concurrent.futures.as_completed(audio_futures):
                completed_audio += 1
                if completed_audio % 10 == 0:
                    print(f"Clipped {completed_audio} / {len(grouped_annotations)} unique files")

        end_audio = timeit.default_timer()
        print("All audio processing finished!")
        
        # Trigger cleanup
        self.closing_audio.set()
        audio_saver.join()
        self.write_audio_manifest() # Ensure the final audio state is flushed to disk
        
        audio_time = end_audio - start_audio
        print(f"Audio processing took {audio_time:.2f}s with {self.audio_workers} threads")


# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == '__main__':
    downloader = SoundDownloader(4, 8, "downloaded_data", True, "BarkleyCanyon_annotations.csv")
    downloader.run()