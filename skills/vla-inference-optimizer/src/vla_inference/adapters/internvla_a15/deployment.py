"""Explicit native/Graph switching for the original target PolicyServer."""

from contextlib import contextmanager
from .readaptation import NativeLoopGraphs, StructuralChanges, OperatorChanges


class Deployment:
    def __init__(self,model,*,structures=(),operators=(),capacity=4,trace=False):
        self.graph=NativeLoopGraphs(model,capacity=capacity,trace=trace)
        self.structure=StructuralChanges(self.graph,structures)
        self.operators=OperatorChanges(model,operators)
        self.enabled=False
        self._parked=None
        if 'rms_vlm_expanded' in operators:
            self.graph.operator_prefix_lengths={358,359,360,362}
        elif 'rms_vlm' in operators:
            self.graph.operator_prefix_lengths={358,365,377,383}
        @contextmanager
        def suspend():
            state=self._detach_extras()
            try:
                yield
            finally:
                self._attach_extras(state)
        self.graph.suspend_extra=suspend

    def _detach_extras(self):
        history=(list(self.structure.originals),list(self.operators.originals),list(self.operators.attributes))
        targets=[(obj,name) for obj,name,_ in history[0]]
        targets += [(obj,'forward') for obj,_ in history[1]]
        targets += [(obj,name) for obj,name,_ in history[2]]
        bindings=[(obj,name,getattr(obj,name)) for obj,name in targets]
        self.operators.disable()
        self.structure.disable()
        return history,bindings

    def _attach_extras(self,state):
        history,bindings=state
        for obj,name,value in bindings:
            setattr(obj,name,value)
        self.structure.originals[:]=history[0]
        self.operators.originals[:]=history[1]
        self.operators.attributes[:]=history[2]
        self.graph.model._readapt_structure=set(self.structure.features)

    def enable(self):
        if self.enabled:
            raise RuntimeError('deployment already enabled')
        self.graph.enable()
        try:
            if self._parked is not None:
                self._attach_extras(self._parked)
                self._parked=None
            else:
                self.structure.enable()
                self.operators.enable()
        except BaseException:
            self.operators.disable()
            self.structure.disable()
            self.graph.disable()
            raise
        self.enabled=True

    def disable(self):
        if not self.enabled:
            return
        self._parked=self._detach_extras()
        self.graph.disable()
        self.enabled=False

    def invalidate(self,revision):
        from vla_inference.runtime.stateful_graph import GraphRevision
        if self.enabled:
            raise RuntimeError('disable before revising weights/configuration')
        self._parked=None
        self.graph.pool.invalidate(GraphRevision(revision,'fresh-readaptation'))
        self.structure.storage.clear()
        self.operators.storage.clear()
        self.operators.packed.clear()

    @contextmanager
    def active(self):
        self.enable()
        try:
            yield self
        finally:
            self.disable()

    def clear(self):
        self.graph.pool.clear()
        if not self.enabled:
            self._parked=None
            self.structure.storage.clear()
            self.operators.storage.clear()
            self.operators.packed.clear()
