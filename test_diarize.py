import asyncio
import hashlib
import json
import os
import pathlib
import pickle
from unittest.mock import MagicMock

import librosa
import numpy as np
from main import WhisperDiarizer

# Path for caching Replicate responses
CACHE_DIR = pathlib.Path(".cache/replicate")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

class CachedDiarizer(WhisperDiarizer):
    def _run_replicate(self, audio_data: np.ndarray) -> list[dict]:
        # Create a hash of the audio data to use as a cache key
        audio_hash = hashlib.sha256(audio_data.tobytes()).hexdigest()
        cache_file = CACHE_DIR / f"{audio_hash}.pkl"

        if cache_file.exists():
            print(f"  [Cache] Loading response for hash {audio_hash[:8]}...")
            with open(cache_file, "rb") as f:
                return pickle.load(f)

        duration = len(audio_data) / 16000
        print(f"  [Replicate] Calling API for hash {audio_hash[:8]} ({duration:.2f}s)")
        # Call the real _run_replicate from the parent class
        results = super()._run_replicate(audio_data)

        # Save the result to cache
        with open(cache_file, "wb") as f:
            pickle.dump(results, f)
        
        return results

async def test_diarizer_with_file(file_path: str, buffer_duration: float = 4.0, sample_duration: float = 3.0):
    print(f"Testing Diarizer with file: {file_path}")
    
    # Load audio
    audio, sr = librosa.load(file_path, sr=16000)
    # Convert to int16 as expected by Diarizer
    audio_int16 = (audio * 32767).astype(np.int16)
    
    # Initialize Diarizer
    diarizer = CachedDiarizer(sample_rate=16000, buffer_duration=buffer_duration, sample_duration=sample_duration)
    
    # Split audio into small chunks (e.g., 1 second) to simulate streaming
    chunk_size_sec = 1.0
    samples_per_chunk = int(sr * chunk_size_sec)
    
    all_results = []
    
    for i in range(0, len(audio_int16), samples_per_chunk):
        chunk = audio_int16[i:i + samples_per_chunk]
        # Skip if chunk is too small? No, Diarizer handles it.
        
        print(f"Processing chunk {i//samples_per_chunk + 1}/{(len(audio_int16)-1)//samples_per_chunk + 1}...")
        results = await diarizer.process(chunk)
        
        if results:
            print(f"  Received {len(results)} segments.")
            for res in results:
                print(f"    [{res['role']}] ({res['start']:.2f}s - {res['end']:.2f}s): {res['content']}")
            all_results.extend(results)
            
    print("\nFinal Results Summary:")
    s = ""
    for res in all_results:
        s += f"[{res['role']}] {res['content']}\n"
    print(s)

    for k, v in diarizer.speaker_registry.items():
        duration = len(v) / 16000
        print(f"Speaker {k}: {duration:.2f}s")

    with open(f"data/test_01_pred_{buffer_duration:.0f}s_{sample_duration:.0f}s.txt", "w") as f:
        f.write(s)

if __name__ == "__main__":
    # Test with the first available mp3 in data/
    data_dir = pathlib.Path("data")
    test_files = list(data_dir.glob("*.mp3"))
    
    if not test_files:
        print("No test files found in data/")
    else:
        # Just use test_01.mp3 if it exists
        test_file = data_dir / "test_01.mp3"
        if not test_file.exists():
            test_file = test_files[0]
            
        asyncio.run(test_diarizer_with_file(
            str(test_file),
            buffer_duration=10.0,
            sample_duration=5.0
            ))
