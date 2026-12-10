from PySide6.QtWidgets import QLabel
__all__ = ['SetpointAggregatorGui']

from PySide6 import QtCore
from PySide6 import QtWidgets

import os

from qudi.core.module import GuiBase
from qudi.util.widgets.scientific_spinbox import ScienDSpinBox
from qudi.util.widgets.toggle_switch import ToggleSwitch
from qudi.logic.setpoint_aggregator_logic import ChannelValue, ChannelInformation
from qudi.core.connector import Connector

_widget_mapping = {int: QtWidgets.QSpinBox, float: ScienDSpinBox}

_power_mapping = {
    "10⁰":1e0,
    "10¹":1e1,
    "10²":1e2,
    "10³":1e3,
    "10⁴":1e4,
    "10⁵":1e5,
    "10⁶":1e6,
    "10⁷":1e7,
    "10⁸":1e8,
    "10⁹":1e9,
}

class SetpointWidget(QtWidgets.QWidget):
    sig_value_changed = QtCore.Signal(ChannelValue)
    sig_enabled_changed = QtCore.Signal(ChannelValue)
    def __init__(self, *args, **kwargs):
        name = kwargs.pop("name")
        dtype = kwargs.pop("dtype")
        unit = kwargs.pop("unit")
        limits = kwargs.pop("limits")
        hwnumber = kwargs.pop("hwnumber")
        super().__init__(*args, **kwargs)
        layout = QtWidgets.QVBoxLayout()
        namelabel = QtWidgets.QLabel(name)
        slider = QtWidgets.QSlider()
        toggle = ToggleSwitch(state_names=("Disabled", "Enabled"))
        layout.addWidget(namelabel)
        layout.addWidget(toggle)
        layout.addWidget(slider)
        self.toggle = toggle
        self.slider = slider
        if dtype is int:
            widget = QtWidgets.QSpinBox()
            self.slider.setMaximum(limits[1])
            self.slider.setMinimum(limits[0])
            self.combo = None
        elif dtype is float:
            widget = ScienDSpinBox()
            div_layout = QtWidgets.QHBoxLayout()
            div_layout.addWidget(QLabel("div."))
            adjustment_widget = QtWidgets.QComboBox()
            adjustment_widget.addItems(list(_power_mapping.keys()))
            div_layout.addWidget(adjustment_widget)
            self.slider.setMinimum(0)
            layout.addLayout(div_layout)
            self.on_divider_change(list(_power_mapping.keys())[3])
            adjustment_widget.setCurrentIndex(3)
            adjustment_widget.currentTextChanged.connect(self.on_divider_change)
            self.combo = adjustment_widget
        else:
            raise ValueError(f"Unsuported dtype {dtype}.")
        widget.setSuffix(unit)
        layout.addWidget(widget)
        toggle.toggled.connect(self.on_toggle_switch_changed)
        slider.valueChanged.connect(self.on_slider_change)
        widget.valueChanged.connect(self.on_spinbox_change)
        self.widget = widget
        self.setLayout(layout)
        self.dtype = dtype
        self.name = name
        self.hwnumber = hwnumber
        self.limits = limits

    def on_toggle_switch_changed(self, val):
        self.sig_enabled_changed.emit(ChannelValue(self.hwnumber, self.name, None, val))

    def on_divider_change(self, txt):
        new_divider = _power_mapping[txt]
        self.slider.blockSignals(True)
        current_maxi = self.slider.maximum()
        current_pos = self.slider.value()
        current_ratio = current_pos/current_maxi
        new_maxi = int(new_divider)
        new_pos = current_ratio * new_maxi
        self.slider.setMaximum(new_maxi)
        self.slider.setValue(int(new_pos))
        self.slider.blockSignals(False)

    def _slider_to_value(self, v: int) -> int | float:
        if self.dtype == float:
            slider_max = self.slider.maximum()
            ratio = v/slider_max
            mini, maxi = self.limits
            return mini + ratio*(maxi-mini)
        else:
            return v

    def _value_to_slider(self, v: int | float) -> int:
        if isinstance(v, float):
            slider_max = self.slider.maximum()
            mini, maxi = self.limits
            return int((v-mini)/(maxi-mini) * slider_max)
        else:
            return v

    def on_slider_change(self, v):
        new_value = self._slider_to_value(v)
        self.sig_value_changed.emit(ChannelValue(self.hwnumber, self.name, new_value, self.toggle.isChecked()))

    def on_spinbox_change(self, v):
        self.sig_value_changed.emit(ChannelValue(self.hwnumber, self.name, v, self.toggle.isChecked()))

    def set_value(self, v: ChannelValue):
        print(f"Setting value {v}")
        self.widget.blockSignals(True)
        self.slider.blockSignals(True)
        self.toggle.blockSignals(True)
        if v.enabled:
            self.toggle.setChecked(True)
            self.widget.setDisabled(False)
            self.slider.setDisabled(False)
        else:
            self.toggle.setChecked(False)
            self.widget.setDisabled(True)
            self.slider.setDisabled(True)
        if v.value is not None:
            self.slider.setValue(self._value_to_slider(v.value))
            self.widget.setValue(self.dtype(v.value))
        self.widget.blockSignals(False)
        self.slider.blockSignals(False)
        self.toggle.blockSignals(False)


class SetpointsWidget(QtWidgets.QToolBox):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._variables_widgets: dict[int, dict[str, SetpointWidget]] = {}

    def create_variable_widgets(self, chnls: list[ChannelInformation], hardware_names: list[str]):
        for hwgroup in self._variables_widgets.values():
            for widget in hwgroup.values():
                widget.sig_value_changed.disconnect()
                widget.sig_enabled_changed.disconnect()
        number_of_items = self.count()
        for _ in range(number_of_items):
            self.removeItem(0)
        self._variables_widgets = {}
        hwwidgets = {}
        hwlayouts = {}
        for chnl in chnls:
            if chnl.hardwarenumber not in self._variables_widgets:
                self._variables_widgets[chnl.hardwarenumber] = {}
                hwwidgets[chnl.hardwarenumber] = QtWidgets.QWidget()
                hwlayouts[chnl.hardwarenumber] = QtWidgets.QHBoxLayout()
                hwwidgets[chnl.hardwarenumber].setLayout(hwlayouts[chnl.hardwarenumber])
            widget = SetpointWidget(name=chnl.name, dtype=chnl.dtype, unit=chnl.unit, limits=chnl.limits, hwnumber=chnl.hardwarenumber)
            hwlayouts[chnl.hardwarenumber].addWidget(widget)
            self._variables_widgets[chnl.hardwarenumber][chnl.name] = widget
        for (i,widget) in hwwidgets.items():
            self.addItem(widget, hardware_names[i])


class SetpointAggregatorWindow(QtWidgets.QMainWindow):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setWindowTitle('qudi: ScanningExcitation')
        self.setDockNestingEnabled(True)
        self.setTabPosition(QtCore.Qt.AllDockWidgetAreas, QtWidgets.QTabWidget.North)
        # icon_path = os.path.join(get_artwork_dir(), 'icons')
        self.setCentralWidget(SetpointsWidget())


class SetpointAggregatorGui(GuiBase):
    setpointslogic = Connector("SetpointAggregatorLogic")
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._mw = SetpointAggregatorWindow()

    def on_activate(self):
        self.build_ui()
        self.setpointslogic().sig_channel_value_updated.connect(self.on_logic_value_updated)
        self.show()

    def on_deactivate(self):
        self._mw.close()
        self.setpointslogic().sig_channel_value_updated.disconnect(self.on_logic_value_updated)

    def show(self):
        self._mw.show()
        self._mw.activateWindow()
        self._mw.raise_()

    def build_ui(self):
        channels = self.setpointslogic().channels
        values = self.setpointslogic().values
        values_dict = {}
        for v in values:
            if v.hardwarenumber not in values_dict:
                values_dict[v.hardwarenumber] = {}
            values_dict[v.hardwarenumber][v.name] = v
        self._mw.centralWidget().create_variable_widgets(channels, self.setpointslogic().hardware_names)
        self.log.debug(f"{self._mw.centralWidget()._variables_widgets}")
        for (hwnumber, chnls) in self._mw.centralWidget()._variables_widgets.items():
            for (name,chnl) in chnls.items():
                chnl.sig_enabled_changed.connect(self.on_value_changed)
                chnl.sig_value_changed.connect(self.on_value_changed)
                chnl.set_value(values_dict[hwnumber][name])

    def on_value_changed(self, v: ChannelValue):
        self.setpointslogic().set_setpoint(v)

    def on_logic_value_updated(self, v: ChannelValue):
        hwnumber = v.hardwarenumber
        name = v.name
        variable_widgets = self._mw.centralWidget()._variables_widgets
        if hwnumber in variable_widgets:
            if name in variable_widgets[hwnumber]:
                variable_widgets[hwnumber][name].set_value(v)

