import traceback
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import asdict
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from PySide6 import QtCore, QtWidgets
from qudi.core.configoption import ConfigOption
from qudi.core.connector import Connector
from qudi.core.module import LogicBase
from qudi.core.statusvariable import StatusVar
from qudi.util.datafitting import FitConfigurationsModel, FitContainer
from qudi.util.datastorage import DataStorageBase
from qudi.util.mutex import Mutex
from uncertainties import ufloat

from qudi.util.tomldatastorage import TOMLHeaderDataStorage


class ScanningExcitationLogic(LogicBase):
    """
    A logic to pilot an `ExcitationScannerInterface`.

    Copy and paste configuration example:
    ```yaml
    excitation_scanner_logic:
        module.Class: 'scanning_excitation_spectroscopy.ScanningExcitationLogic'
        options:
            beep: True # default
            watchdog_repeat_time_ms: 500 # default
            save_idle_to_global_metadata: True # save the current idle value to global metadata
        connect:
            scanner: excitation_scanner_hardware
    ```

    The `beep` option makes the computer beep when a scan finishes to make sure any
    low attention-span postdoc notices the end of the acquisition. The 
    `watchdog_repeat_time_ms` COntrols how often the logic checks on the scanning
    hardware. The `save_idle_to_global_metadata` option makes the idle frequency being saved
    in the global metadata of Qudi.
    """
    _scanner = Connector(name='scanner', interface='ExcitationScannerInterface')

    _watchdog_repeat_time = ConfigOption(name="watchdog_repeat_time_ms", default=500)
    _beep = ConfigOption(name="beep", default=True)
    _save_idle_to_global_metadata = ConfigOption(name='save_idle_to_global_metadata', default=True)

    _spectrum = StatusVar(name='spectrum', default=[None, None, None])
    _fit_region = StatusVar(name='fit_region', default=[0, 1])
    _fit_config = StatusVar(name='fit_config', default=dict())
    _notes = StatusVar(name='notes', default="")
    _display_channel_column_number = StatusVar(name='display_channel_column_number', default=0)
    _scroll_divider_decade = StatusVar(name="scroll_divider_decade", default=3)

    _sig_get_spectrum = QtCore.Signal(bool)

    sig_data_updated = QtCore.Signal()
    sig_state_updated = QtCore.Signal()
    sig_scanner_state_updated = QtCore.Signal(str)
    sig_scanner_variables_updated = QtCore.Signal()
    sig_fit_updated = QtCore.Signal(str, object)
    sig_new_information_message = QtCore.Signal(str)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self._fit_config_model = None
        self._fit_container = None

        self._logic_id = None

        # locking for thread safety
        self._lock = Mutex()

        self._stop_acquisition = False
        self._acquisition_running = False
        self._fit_results = None
        self._fit_method = ''
        self._watchdog_timer = QtCore.QTimer(parent=self)
        self._scanner_start_requested = False

    def on_activate(self):
        """ Initialisation performed during activation of the module.
        """
        self._fit_config_model = FitConfigurationsModel(parent=self)
        self._fit_config_model.load_configs(self._fit_config)
        self._fit_container = FitContainer(parent=self, config_model=self._fit_config_model)
        self.fit_region = self._fit_region

        display_channel_is_correct = self._display_channel_column_number in self._scanner().data_format.data_column_number
        if not display_channel_is_correct:
            self._display_channel_column_number = self._scanner().data_format.data_column_number[0]
        spectrum_shape_is_correct = len(self._spectrum) == len(self._scanner().data_format.data_column_names)
        if not spectrum_shape_is_correct:
            self.log.info("resetting spectrum")
            self._spectrum = [None for _ in range(len(self._scanner().data_format.data_column_names))]
        if self._save_idle_to_global_metadata:
            DataStorageBase.add_global_metadata(self.module_name, {"idle": self.idle, "idle_unit": "Hz"}, overwrite=True)

        self._sig_get_spectrum.connect(self.get_spectrum, QtCore.Qt.QueuedConnection)
        self._watchdog_timer.setSingleShot(True)
        self._watchdog_timer.timeout.connect(self._watchdog, QtCore.Qt.QueuedConnection)
        self._watchdog_timer.start(100)

    def on_deactivate(self):
        """ Reverse steps of activation
        """
        self._sig_get_spectrum.disconnect()
        self._fit_config = self._fit_config_model.dump_configs()

    def stop(self) -> None:
        """Stop any currently running acquisition."""
        self._stop_acquisition = True

    def run_get_spectrum(self, reset:bool=True):
        """Run `get_spectrum` in the thread of the logic."""
        self._sig_get_spectrum.emit(reset)

    def get_spectrum(self, reset:bool=True) -> npt.NDArray[np.float64]:
        """
        Acquire a spectrum with the current settings.

        If `reset` is `True`, clear the old data before running the acquisition.
        """
        self._stop_acquisition = False
        if reset:
            ncols = len(self._scanner().data_format.data_column_names)
            with self._lock:
                self._spectrum = [None for _ in range(ncols)]
        self.sig_state_updated.emit()

        self._scanner().start_scan()
        self._scanner_start_requested = True
        self.__start_watchdog_timer()

        return self.spectrum

    def __start_watchdog_timer(self):
        # A timer can only be started from its own thread, so this method ensures
        # that it is being started in the thread of the logic.
        try:
            if self.thread() is not QtCore.QThread.currentThread():
                self._watchdog_timer.setInterval(self._watchdog_repeat_time)
                QtCore.QMetaObject.invokeMethod(self._watchdog_timer,
                                                "start",
                                                QtCore.Qt.BlockingQueuedConnection)
            else:
                pass

        except:
            self.log.exception("")

    @property
    def acquisition_running(self) -> bool:
        """Returns `True` when an acquisition is running."""
        return self._scanner().scan_running

    @property
    def spectrum(self) -> npt.NDArray[np.float64] | None:
        """Get the current spectrum, accounting for the current `display_channel_column_number`."""
        with self._lock:
            if self._spectrum[self._display_channel_column_number] is None:
                return None
            return np.copy(self._spectrum[self._display_channel_column_number])

    def get_spectrum_at_x(self, x:float, step_num:int=0) -> float:
        """
        Get the value of the current spectrum at frequency `x`, for step number `step_num`.
        """
        if self.frequency is None or self.spectrum is None:
            return np.nan
        roi = self.step_number==step_num
        return np.interp(x, self.frequency[roi], self.spectrum[roi])

    @property
    def frequency(self) -> npt.NDArray[np.float64] | None:
        """Get the current frequency array."""
        with self._lock:
            if self._spectrum[self._scanner().data_format.frequency_column_number] is None:
                return None
            return np.copy(self._spectrum[self._scanner().data_format.frequency_column_number])

    @property
    def step_number(self) -> npt.NDArray[np.float64] | None:
        """Get the current step number array."""
        with self._lock:
            if self._spectrum[self._scanner().data_format.step_number_column_number] is None:
                return None
            return np.copy(self._spectrum[self._scanner().data_format.step_number_column_number])

    @property
    def time(self) -> npt.NDArray[np.float64] | None:
        """Get the current step time array."""
        with self._lock:
            if self._spectrum[self._scanner().data_format.time_column_number] is None:
                return None
        return np.copy(self._spectrum[self._scanner().data_format.time_column_number])
        
    def get_figure(self):
        figure, ax1 = plt.subplots()
        med = np.median(self.frequency)
        rescale_factor_freq, prefix_freq = self._get_si_scaling(np.max(self.frequency)-med)
        rescale_factor, prefix = self._get_si_scaling(np.max(self.spectrum))

        n_step = np.unique(self.step_number)
        for i in n_step:
            roi = self.step_number == i
            freq = (self.frequency[roi] - med) / rescale_factor_freq
            count = self.spectrum[roi] / rescale_factor
            ax1.plot(freq,
                     count,
                     linestyle=':',
                     linewidth=0.5,
                     )

        fit_displayed = self.fit_method != 'No Fit' and self.fit_results is not None
        if fit_displayed:
            frequency = (self.fit_results.high_res_best_fit[0]-med) / rescale_factor_freq

            ax1.plot(frequency,
                     self.fit_results.high_res_best_fit[1] / rescale_factor,
                     linestyle=':',
                     linewidth=0.5,
                     label="Fit",
                     )
            # these are matplotlib.patch.Patch properties
            props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
            textstr = f"fit method: {self.fit_method}\nfit results:\n"
            for (name,param) in self.fit_results.params.items():
                try:
                    if np.isfinite(param.stderr):
                        textstr += f"  - {name} = {ufloat(param.value, param.stderr)}\n"
                    else:
                        textstr += f"  - {name} = {param.value}\n"
                except Exception as e:
                    self.log.error(f"Failed to evaluate stderr for the fit parameter {name}")
            textstr += f"fit region: {self.fit_region}"
            # place a text box in upper left in axes coords
            ax1.text(0.05, 0.95, textstr, transform=ax1.transAxes, fontsize=14,
        verticalalignment='top', bbox=props)

        ax1.set_xlabel(f"Frequency ({prefix_freq}Hz)")
        ax1.set_ylabel(f'Intensity ({prefix} count)')
        figure.tight_layout()
        return figure

    def save_spectrum_data(self, name_tag:str='', root_dir:str | None=None, parameter:dict | None=None) -> str:
        """ Saves the current spectrum data to a file.
        @param string name_tag: postfix name tag for saved filename.
        @param string root_dir: overwrite the file position in necessary
        @param dict parameter: additional parameters to add to the saved file
        """

        timestamp = datetime.now()

        # write experimental parameters
        scan_variables = {'repetitions': self.repetitions,
                      'exposure' : self.exposure_time,
                      }

        for (variable, value) in self._scanner().control_dict.items():
            scan_variables[variable] = asdict(value)

        parameters = {
            'scan_setup': scan_variables
        }

        if self.fit_method != 'No Fit' and self.fit_results is not None:
            fit_setup = {}
            fit_setup['method'] = self.fit_method
            fit_setup['results'] = {k:{"value":v.value, "stderr":v.stderr, "min":v.min, "max":v.max} for k,v in dict(self.fit_results.params).items()}
            fit_setup['region'] = self.fit_region
            parameters['fit'] = fit_setup

        if parameter:
            parameters.update(parameter)

        if self.frequency is None or self.spectrum is None or self.step_number is None:
            self.log.error('No data to save.')
            return
        data = []
        header = []
        for (colname, colunit, col) in zip(self._scanner().data_format.data_column_names, self._scanner().data_format.data_column_unit, self._spectrum):
            if col is None:
                self.log.error('No spectrum to save.')
                return ""
            data.append(col)
            header.append(f"{colname} ({colunit})")
        file_label = 'spectrum' + name_tag
        # save the date to file
        ds = TOMLHeaderDataStorage(root_dir=self.module_default_data_dir if root_dir is None else root_dir,
                             include_global_metadata=True)
        file_path, _, _ = ds.save_data(np.array(data).T,
                                       column_headers=header,
                                       metadata=parameters,
                                       nametag=file_label,
                                       timestamp=timestamp,
                                       notes=self._notes,
                                       column_dtypes=[float] * len(header))

        ds.save_thumbnail(self.get_figure(), file_path=file_path.rsplit('.', 1)[0])

        self.log.debug(f'Spectrum saved to:{file_path}')
        self.sig_new_information_message.emit(f'Spectrum saved to:{file_path}')
        return file_path

    @staticmethod
    def _get_si_scaling(number:float) -> tuple[float, str]:

        prefix = ['', 'k', 'M', 'G', 'T', 'P']
        prefix_index = 0
        rescale_factor = 1

        # Rescale spectrum data with SI prefix
        while number / rescale_factor > 1000:
            rescale_factor = rescale_factor * 1000
            prefix_index = prefix_index + 1

        intensity_prefix = prefix[prefix_index]
        return rescale_factor, intensity_prefix

    @property
    def exposure_time(self) -> float:
        """Get the current exposure time."""
        return self._scanner().get_exposure_time()

    @exposure_time.setter
    def exposure_time(self, value:float):
        self._scanner().set_exposure_time(value)
        self.sig_state_updated.emit()

    @property
    def repetitions(self) -> int:
        """Get the current number of repetitions."""
        return self._scanner().get_repeat_number()
    @repetitions.setter
    def repetitions(self, v:int):
        self._scanner().set_repeat_number(v)
        n = self._scanner().number_of_acquisitions_per_step * self.repetitions
        self.sig_new_information_message.emit(f"Total number of points is {n}.")
    @property
    def idle(self)->float:
        """Get the current idle value."""
        return self._scanner().get_idle_value()
    @idle.setter
    def idle(self, v:float):
        if self._save_idle_to_global_metadata:
            DataStorageBase.add_global_metadata(self.module_name, {"idle": v, "idle_unit": "Hz"}, overwrite=True)
        self._scanner().set_idle_value(v)
    @property
    def notes(self)->str:
        """Get the current text notes."""
        return self._notes
    @notes.setter
    def notes(self, v:float):
        self._notes = str(v)

    @property 
    def variables(self)->dict:
        """Get the current fictionary of control variables."""
        return self._scanner().control_dict
    @property 
    def suggested_control_groups(self) -> OrderedDict[str, Iterable[str]]:
        """
        Get suggested groups of control variables for the UI. 
        """
        return self._scanner().suggested_control_groups
    def set_variable(self, name:str, value):
        """Set the `value` of control variable `name`."""
        self._scanner().set_control(name, value)
        self.sig_scanner_variables_updated.emit()
        n = self._scanner().number_of_acquisitions_per_step * self.repetitions
        self.sig_new_information_message.emit(f"Total number of points is {n}.")

    def available_channels(self)->Iterable[str]:
        """List the available data channels."""
        indices = self._scanner().data_format.data_column_number
        return [self._scanner().data_format.data_column_names[i] for i in indices]

    @property
    def display_channel_column_number(self)->int:
        """Get the column number of the data channel currently selected for display."""
        return self._display_channel_column_number
    @display_channel_column_number.setter
    def display_channel_column_number(self, v:int):
        self._display_channel_column_number = v
        self.sig_data_updated.emit()
    def set_display_channel_from_name(self, name:str):
        """Set `display_channel_column_number` from the name of the channel."""
        self.display_channel_column_number = self._scanner().data_format.data_column_names.index(name)

    def _watchdog(self):
        try:
            with self._lock:
                ncols = len(self._scanner().data_format.data_column_names)
                data = self._scanner().get_current_data()
                if len(data) > 0:
                    self._spectrum = [data[:,i] for i in range(ncols)]
            self.sig_data_updated.emit()
            st = self._scanner().state_display
            self.sig_scanner_state_updated.emit(st)
            if self._scanner_start_requested or self._scanner().scan_running:
                self._scanner_start_requested = not self._scanner().scan_running
                if self._stop_acquisition:
                    self._scanner().stop_scan()
                    self._stop_acquisition = False
                self._watchdog_timer.start(self._watchdog_repeat_time)
            else:
                if self._beep:
                    QtWidgets.QApplication.instance().beep()
                if self.frequency is not None:
                    self.fit_region = (min(self.frequency), max(self.frequency))
                    # self.idle = (min(self.frequency) + max(self.frequency)) / 2
                    self.sig_state_updated.emit()
        except:
            self.log.exception("")



    ################
    # Fitting things

    def delete_current_fit(self):
        self._fit_results = None
        self.sig_fit_updated.emit(self.fit_method, self._fit_results)


    @property
    def fit_config_model(self):
        return self._fit_config_model

    @property
    def fit_container(self):
        return self._fit_container

    def do_fit(self, fit_method):
        self.log.debug("do a fit")
        if fit_method == 'No Fit':
            self.sig_fit_updated.emit('No Fit', None)
            return 'No Fit', None

        self.fit_region = self._fit_region
        if self.frequency is None or self.spectrum is None:
            self.log.error('No data to fit.')
            self.sig_fit_updated.emit('No Fit', None)
            return 'No Fit', None

        step_num = self._fit_region[2]
        roi_step = self.step_number == step_num
        frequency = self.frequency[roi_step]
        roi = (self._fit_region[0] <= frequency) & (frequency <= self._fit_region[1])
        
        self.log.debug("Roi built")
        if not roi.any():
            self.log.error('Fit region limited the data to less than two points. Fit not possible.')
            self.sig_fit_updated.emit('No Fit', None)
            return 'No Fit', None
        self.log.debug("Roi selected")

        frequency = frequency[roi]
        y_data = self.spectrum[roi_step][roi]
        self.log.debug("Data selected")

        try:
            self._fit_method, self._fit_results = self._fit_container.fit_data(fit_method, frequency, y_data)
        except:
            self.log.exception(f'Data fitting failed:\n{traceback.format_exc()}')
            self.sig_fit_updated.emit('No Fit', None)
            return 'No Fit', None

        self.sig_fit_updated.emit(self._fit_method, self._fit_results)
        self.log.debug("done")
        return self._fit_method, self._fit_results

    @property
    def fit_results(self):
        return self._fit_results

    @property
    def fit_method(self):
        return self._fit_method

    @property
    def fit_region(self):
        return self._fit_region

    @fit_region.setter
    def fit_region(self, fit_region):
        if len(fit_region) == 2:
            fit_region = (fit_region[0], fit_region[1], 0)
        #assert len(fit_region) == 3, f'fit_region has to be of length 3 but was {len(fit_region)}'

        if self.frequency is None:
            return
        fit_region = fit_region if fit_region[0] <= fit_region[1] else (fit_region[1], fit_region[0], fit_region[2])
        new_region = (max(min(self.frequency), fit_region[0]), min(max(self.frequency), fit_region[1]), fit_region[2])
        self._fit_region = new_region
        self.sig_state_updated.emit()

    @property
    def idle_value_limits(self):
        return self._scanner().constraints.idle_value_limits

    @property
    def scroll_divider_decade(self):
        return self._scroll_divider_decade
    def set_scroll_divider_decade(self, v):
        self._scroll_divider_decade = v
