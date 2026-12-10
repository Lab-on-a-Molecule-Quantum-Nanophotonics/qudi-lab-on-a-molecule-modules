from typing import Union, Type
from dataclasses import dataclass
from PySide6 import QtCore

from qudi.util.mutex import RecursiveMutex
from qudi.core.connector import Connector, ConnectorList
from qudi.core.configoption import ConfigOption
from qudi.core.module import LogicBase
from qudi.util.network import netobtain
from qudi.interface.process_control_interface import ProcessControlConstraints
from qudi.util.network import netobtain

_Real = Union[int, float]

@dataclass
class ChannelInformation:
    hardwarenumber: int
    name: str
    unit: str
    limits: tuple[_Real, _Real]
    dtype: Union[Type[int], Type[float]]

@dataclass
class ChannelValue:
    hardwarenumber: int
    name: str
    value: _Real | None
    enabled: bool

class SetpointAggregatorLogic(LogicBase):
    setpoints = ConnectorList("ProcessSetpointInterface")

    sig_channel_value_updated = QtCore.Signal(ChannelValue)
    _watchdog_repeat_time = ConfigOption(name="watchdog_repeat_time_ms", default=500)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._channels: list[ChannelInformation] = [] 
        self._values: list[ChannelValue] = []
        self._watchdog_timer = QtCore.QTimer(parent=self)
        self._lock = RecursiveMutex()
        self._running = True
        self._values_index = dict()

    def on_activate(self):
        with self._lock:
            self._channels = []
            self._values = []
            self._values_index = {}
            for (i,hw) in enumerate(self.setpoints):
                constraints = hw.constraints
                self._values_index[i] = {}
                for (j,ch) in enumerate(constraints.setpoint_channels):
                    self._values_index[i][ch] = j
                    info = ChannelInformation(
                        i, ch,
                        constraints.channel_units[ch],
                        constraints.channel_limits[ch],
                        constraints.channel_dtypes[ch]
                    )
                    self._channels.append(info)
                    enabled = hw.get_activity_state(ch)
                    if enabled:
                        self._values.append(ChannelValue( i, ch, hw.get_setpoint(ch), True))
                    else:
                        self._values.append(ChannelValue( i, ch, hw.get_setpoint(ch), False))
        self._running = True
        self._watchdog_timer.setSingleShot(True)
        self._watchdog_timer.timeout.connect(self._watchdog, QtCore.Qt.QueuedConnection)
        self._watchdog_timer.start(100)

    def on_deactivate(self):
        self._running = False

    @property
    def channels(self):
        with self._lock:
            return self._channels.copy()

    @property
    def values(self):
        with self._lock:
            return self._values.copy()

    @property
    def hardware_names(self):
        return [hw.name for hw in self.setpoints]

    def set_setpoint(self, value:ChannelValue):
        with self._lock:
            self.log.info(f"Setting setpoint {value}")
            hw = self.setpoints[value.hardwarenumber]
            if value.enabled:
                hw.set_activity_state(value.name, True)
                if value.value is not None:
                    hw.set_setpoint(value.name, value.value)
            else:
                hw.set_activity_state(value.name, False)
            self._values[self._values_index[value.hardwarenumber][value.name]] = value
            self.sig_channel_value_updated.emit(value)

    def _watchdog(self):
        if not self._running:
            return
        new_values = []
        send_updates_for = []
        with self._lock:
            for (i, old_value) in enumerate(self.values):
                hw = self.setpoints[old_value.hardwarenumber]
                enabled = hw.get_activity_state(old_value.name)
                if enabled:
                    new_value = ChannelValue(old_value.hardwarenumber, old_value.name, hw.get_setpoint(old_value.name), True)
                else:
                    new_value = ChannelValue(old_value.hardwarenumber, old_value.name, None, False)
                if new_value != old_value:
                    send_updates_for.append(i)
                new_values.append(new_value)
            self._values = new_values
        for i in send_updates_for:
            self.sig_channel_value_updated.emit(new_values[i])
        if self._running:
            self._watchdog_timer.start(self._watchdog_repeat_time)


