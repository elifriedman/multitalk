import io
import asyncio
import logging
import replicate
import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)

class Diarizer:
    def __init__(self, sample_rate=16000):
        self.sample_rate = sample_rate

    async def process(self, audio: np.ndarray, detected_pause: bool = False) -> list[dict]:
        return []

class TestDiarizer(Diarizer):
    def __init__(self, sample_rate=16000):
        super().__init__(sample_rate)
        self.previous_duration = 0.0
        self.audio_duration = 0.0
        self.current_speaker = 0

    async def process(self, audio: np.ndarray, detected_pause: bool = False) -> list[dict]:
        duration = len(audio) / self.sample_rate
        logger.debug(f"Processing audio with duration={duration:.3f} and detected_pause={detected_pause}")
        self.audio_duration += duration
        if detected_pause:
            self.current_speaker += 1
            previous_duration = self.previous_duration
            self.previous_duration = self.audio_duration
            return [{
                "role": f"Speaker {self.current_speaker}",
                "start": previous_duration,
                "end": self.audio_duration,
            }]
        return []


class WhisperDiarizer(Diarizer):
    def __init__(self, sample_rate=16000, buffer_duration=4.0, gap_threshold: float =0.5, sample_duration: float = 3):
        super().__init__(sample_rate)
        self.buffer_size = int(sample_rate * buffer_duration)
        self.gap_threshold = gap_threshold
        
        self.buffer = np.array([], dtype=np.int16)
        
        # Speaker persistence
        # Map persistent_id -> audio_sample (np.int16)
        self.speaker_registry = {}
        self.next_speaker_id = 1
        self.sample_duration_sec = sample_duration # how much audio to keep per speaker
        
    async def process(self, audio: np.ndarray, detected_pause: bool = False) -> list[dict]:
        # Ensure we have a flat 1D array
        if audio.ndim > 1:
            audio = audio.squeeze()
            
        # Convert float32 to int16 if needed
        if audio.dtype == np.float32:
            audio = (audio * 32767).astype(np.int16)
            
        # Append audio to buffer
        self.buffer = np.concatenate((self.buffer, audio))
        
        results = []
        # If buffer is full, process
        if len(self.buffer) >= self.buffer_size:
            # Take the chunk
            chunk = self.buffer[:self.buffer_size]
            self.buffer = self.buffer[self.buffer_size:] # Keep overflow
            
            try:
                # Prepare context and chunk
                full_audio, context_info = self._prepare_audio_with_context(chunk)
                
                # Run Replicate
                raw_segments = await asyncio.to_thread(self._run_replicate, full_audio)
                
                # Map segments
                results = self._process_segments(raw_segments, context_info, full_audio)
            
            except Exception as e:
                logger.error(f"Replicate error: {e}")
                
        return results

    def _prepare_audio_with_context(self, chunk: np.ndarray) -> tuple[np.ndarray, list[dict]]:
        """
        Concatenates stored speaker samples with the new chunk.
        Returns:
            full_audio: np.ndarray
            context_info: list of dicts [{'role': 'Speaker 1', 'start': 0.0, 'end': 2.0}, ...] containing expected positions of known speakers.
        """
        context_audio = np.array([], dtype=np.int16)
        context_info = []
        current_time = 0.0
        
        # Sort keys to ensure deterministic order (though dictionary order is preserved in recent python, safer to sort)
        sorted_speakers = sorted(self.speaker_registry.keys())
        
        for spk_id in sorted_speakers:
            sample = self.speaker_registry[spk_id]
            duration = len(sample) / self.sample_rate
            
            context_audio = np.concatenate((context_audio, sample)) if context_audio.size > 0 else sample
            
            context_info.append({
                "role": spk_id,
                "start": current_time,
                "end": current_time + duration
            })
            current_time += duration
            
        full_audio = np.concatenate((context_audio, chunk)) if context_audio.size > 0 else chunk
        return full_audio, context_info

    def _run_replicate(self, audio_data: np.ndarray) -> list[dict]:
        logger.info(f"Sending {len(audio_data)} samples to Replicate")
        
        buffer = io.BytesIO()
        sf.write(buffer, audio_data, self.sample_rate, format="WAV")
        buffer.seek(0)
        
        for i in range(4):
            try:
                output = replicate.run(
                    "victor-upmeet/whisperx-a40-large:1395a1d7aa48a01094887250475f384d4bae08fd0616f9c405bb81d4174597ea",
                    input={
                        "debug": False,
                        "vad_onset": 0.5,
                        "audio_file": buffer,
                        "batch_size": 64,
                        "vad_offset": 0.363,
                        "diarization": True,
                        "huggingface_access_token": os.environ.get("HUGGINGFACE_TOKEN"),
                        "temperature": 0,
                        "align_output": True
                    }
                )
                
                if not output or "segments" not in output:
                    return []
                    
                return output["segments"]
                
            except Exception as e:
                logger.error(f"Replicate API call failed: {e}")
                return []
        logger.error(f"Replicate API call failed too many times")
        return []

    def _process_segments(self, segments: list[dict], context_info: list[dict], full_audio: np.ndarray) -> list[dict]:
        # Logic extracted and refined
        context_duration = context_info[-1]["end"] if context_info else 0.0
        
        # 1. Build map: ReplicateID -> PersistentID
        replicate_to_persistent = {}
        
        # We assume context segments come first.
        for seg in segments:
            if seg["end"] <= context_duration:
                mid = (seg["start"] + seg["end"]) / 2
                rep_spk = seg.get("speaker")
                if rep_spk:
                    for info in context_info:
                        if info["start"] <= mid < info["end"]:
                            # We found a mapping
                            # Note: handle conflict? Latest mapping wins?
                            replicate_to_persistent[rep_spk] = info["role"]
                            break
        
        # 2. Filter and map new segments
        final_results = []
        last_end = 0.0 # relative to new chunk start
        
        sorted_segments = [s for s in segments if s["start"] >= context_duration]
        
        for seg in sorted_segments:
            # Adjust timestamps relative to new chunk
            start = seg["start"] - context_duration
            end = seg["end"] - context_duration
            rep_spk = seg.get("speaker")
            
            persistent_role = "unknown"
            if rep_spk:
                if rep_spk in replicate_to_persistent:
                    persistent_role = replicate_to_persistent[rep_spk]
                else:
                    # New speaker found!
                    role_name = f"Speaker {self.next_speaker_id}"
                    self.next_speaker_id += 1
                    persistent_role = role_name
                    replicate_to_persistent[rep_spk] = role_name
                    
                    # Extract sample for registry
                    # sample start/end in full_audio = seg['start'], seg['end']
                    # We want ~2 seconds
                    
                    # Ensure we don't go out of bounds (though seg came from audio)
                    # Use integer indices
                    s_idx = int(seg["start"] * self.sample_rate)
                    e_idx = int(seg["end"] * self.sample_rate)
                    
                    # Limit to max duration
                    max_samples = int(self.sample_duration_sec * self.sample_rate)
                    if e_idx - s_idx > max_samples:
                        e_idx = s_idx + max_samples
                        
                    sample_audio = full_audio[s_idx:e_idx]
                    self.speaker_registry[role_name] = sample_audio
                    logger.info(f"Registered new speaker: {role_name}")
            
            # Gap detection (relative to new chunk)
            if start - last_end > self.gap_threshold:
                 final_results.append({
                    "role": "silence",
                    "content": "",
                    "start": last_end,
                    "end": start
                 })
            
            final_results.append({
                "role": persistent_role,
                "content": seg.get("text", "").strip(),
                "start": start,
                "end": end
            })
            last_end = end

        # Trailing silence (relative to new chunk)
        # full_audio length - context_duration = new_chunk duration
        new_chunk_duration = (len(full_audio) / self.sample_rate) - context_duration
        if new_chunk_duration - last_end > self.gap_threshold:
             final_results.append({
                "role": "silence",
                "content": "",
                "start": last_end,
                "end": new_chunk_duration
             })
             
        return final_results
