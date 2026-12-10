"""Replay a function as a CUDA graph."""

import torch


class GraphedCall:
    """Run `fn` eagerly for `warmup` calls, then record it in a CUDA graph and replay it.

    `fn` takes no arguments and reads its inputs from tensors at fixed addresses. A call returns
    the result of `fn`: the eager result during the warmup, then the outputs of the capture,
    which every replay overwrites in place. With `side_stream`, the warmup and the capture run on
    a side stream.
    """

    def __init__(self, fn, warmup: int, side_stream: bool = False):
        self.fn = fn
        self.warmup = warmup
        self.side_stream = side_stream
        self.graph: torch.cuda.CUDAGraph | None = None
        self.calls = 0
        self.stream: torch.cuda.Stream | None = None
        self.outputs = None

    def __call__(self):
        if self.graph is not None:
            self.graph.replay()
            return self.outputs
        stream = None
        if self.side_stream:
            stream = self.stream = self.stream or torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            if self.calls < self.warmup:
                self.calls += 1
                self.outputs = self.fn()
            else:
                self.graph = torch.cuda.CUDAGraph()
                # thread_local: DataLoader threads may call CUDA during the capture.
                with torch.cuda.graph(self.graph, stream=stream, capture_error_mode="thread_local"):
                    self.outputs = self.fn()
                self.graph.replay()
        if stream is not None:
            torch.cuda.current_stream().wait_stream(stream)
        return self.outputs
