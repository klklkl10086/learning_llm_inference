import torch
from .model_runner import ModelRunner
from .scheduler import BatchKind, BatchPlan, Request

class Engine:
    def add_request(...):
        ...

    def step(...):
        ...

    def has_unfinished_requests(...):
        ...

    def get_request(...):
        ...