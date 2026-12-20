"""Release completed warmup buffers before allocating the measured decode batch."""
from batch_decode import BatchDecoder
import torch

class MemoryDecoder(BatchDecoder):
    def warm(self, frames, sizes):
        runtime = self.runtime
        with torch.cuda.stream(runtime.stream):
            prepared = runtime.prepare_decode(frames, sizes)
            prepared["call"]()
            runtime.stream.synchronize()

    def submit(self, frames, sizes):
        shape = self.runtime.decode_signature(sizes)
        if shape not in self.warmed:
            self.warm(frames, sizes)
            self.warmed.add(shape)
            torch.cuda.empty_cache()
        return super().submit(frames, sizes)
