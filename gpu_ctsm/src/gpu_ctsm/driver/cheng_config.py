"""Versioned historical-replay input configuration for one Cheng member.

The configuration names the supplied Panama surface/domain files, the forcing
archive, one zero-based parameter row, and every atmospheric and resampling
choice required by the existing adapters. It composes the accepted readers in
:mod:`gpu_ctsm.io`, the explicit
:class:`~gpu_ctsm.driver.forcing.ForcingPolicy`, and the confirmed
:func:`~gpu_ctsm.driver.spinup.cheng_cycles` schedule.

This module deliberately does not reconstruct cold-start state, infer a clock
basis/longwave/CO2 value from the archive, or claim historical replay. The
archived restart and original run configuration are unavailable. A configuration
must pin its cold-start source and assumptions; parameter-row selection is
reported separately from the still-unproven history/CTSM mapping.
"""
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import math
from pathlib import Path
import numpy as np

from ..io.forcing import ForcingSeries, load_forcing, resample_forcing
from ..io.static import ParameterTable, SiteStatic, load_parameter_table, load_site_static
from .forcing import ForcingPolicy, PreparedForcing, prepare_forcing
from .spinup import ForcingCycle, cheng_cycles


CONFIG_VERSION = 1


class ChengConfigError(ValueError):
    """An invalid configuration, member selection, site, or forcing archive."""


def _object(value, name):
    if not isinstance(value, dict):
        raise ChengConfigError(f"{name} must be a JSON object")
    return value


def _check_keys(value, required, optional, name):
    missing = sorted(set(required) - set(value))
    if missing:
        raise ChengConfigError(f"{name} is missing required key(s): {', '.join(missing)}")
    unknown = sorted(set(value) - set(required) - set(optional))
    if unknown:
        raise ChengConfigError(f"{name} has unknown key(s): {', '.join(unknown)}")


def _number(value, name, *, minimum=None, maximum=None, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ChengConfigError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ChengConfigError(f"{name} must be finite")
    if positive and result <= 0.0:
        raise ChengConfigError(f"{name} must be positive")
    if minimum is not None and result < minimum:
        raise ChengConfigError(f"{name} must be at least {minimum}")
    if maximum is not None and result > maximum:
        raise ChengConfigError(f"{name} must be at most {maximum}")
    return result


def _integer(value, name, *, minimum=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ChengConfigError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise ChengConfigError(f"{name} must be at least {minimum}")
    return value


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ChengConfigError(f"{name} must be a nonempty string")
    return value.strip()


def _path(value, name, base_dir):
    if not isinstance(value, str) or not value.strip():
        raise ChengConfigError(f"{name} must be a nonempty path string")
    path = Path(value).expanduser()
    if not path.is_absolute() and base_dir is not None:
        path = Path(base_dir).expanduser() / path
    return path.resolve()


@dataclass(frozen=True)
class SiteCoordinates:
    """Explicit site identity checked against both static and forcing inputs."""

    latitude: float
    longitude: float
    tolerance_degrees: float = 1e-3

    def __post_init__(self):
        latitude = _number(self.latitude, "site.latitude", minimum=-90.0, maximum=90.0)
        longitude = _number(self.longitude, "site.longitude")
        tolerance = _number(self.tolerance_degrees, "site.tolerance_degrees", positive=True)
        # The archive readers normalize east-positive longitudes to [-180,180).
        longitude = (longitude + 180.0) % 360.0 - 180.0
        object.__setattr__(self, "latitude", latitude)
        object.__setattr__(self, "longitude", longitude)
        object.__setattr__(self, "tolerance_degrees", tolerance)

    def matches(self, latitude, longitude):
        angular = abs((float(longitude) - self.longitude + 180.0) % 360.0 - 180.0)
        return (abs(float(latitude) - self.latitude) <= self.tolerance_degrees
                and angular <= self.tolerance_degrees)


@dataclass(frozen=True)
class LongwaveConfiguration:
    """Explicit longwave policy; hourly forcing lacks a supplied longwave field."""

    policy: str
    constant_wm2: float | None = None

    def __post_init__(self):
        if self.policy not in ("provided", "constant"):
            raise ChengConfigError("atmosphere.longwave.policy must be provided or constant")
        if self.policy == "constant":
            if self.constant_wm2 is None:
                raise ChengConfigError(
                    "constant longwave policy requires an explicit atmosphere.longwave.constant_wm2")
            constant = _number(self.constant_wm2, "atmosphere.longwave.constant_wm2",
                               minimum=0.0)
            object.__setattr__(self, "constant_wm2", constant)
        elif self.constant_wm2 is not None:
            raise ChengConfigError(
                "provided longwave policy cannot also specify a constant value")


@dataclass(frozen=True)
class ColdStartConfiguration:
    """Pinned cold-start provenance, never a reconstructed initial state."""

    state_archived: bool
    source: str
    assumptions: tuple[str, ...]

    def __post_init__(self):
        if not isinstance(self.state_archived, bool):
            raise ChengConfigError("cold_start.state_archived must be true or false")
        if self.state_archived:
            raise ChengConfigError(
                "an archived cold-start state is not available; record state_archived as false "
                "and pin the reconstruction source and assumptions instead")
        source = _text(self.source, "cold_start.source")
        if isinstance(self.assumptions, str) or not isinstance(self.assumptions, (tuple, list)):
            raise ChengConfigError("cold_start.assumptions must be a list of explicit assumptions")
        assumptions = tuple(_text(value, "cold_start.assumptions[]") for value in self.assumptions)
        if not assumptions:
            raise ChengConfigError("cold_start.assumptions must not be empty")
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "assumptions", assumptions)


@dataclass(frozen=True)
class ChengReplayConfig:
    """Loadable, versioned choices for one zero-based ensemble member.

    ``forcing_files`` is an explicit subset selection for a bounded run. Omit it
    to select and validate the complete 2003--2016 monthly archive.
    """

    version: int
    member_index: int
    forcing_directory: Path
    forcing_files: tuple[str, ...] | None
    surface_path: Path
    domain_path: Path
    parameter_path: Path
    site: SiteCoordinates
    clock_basis: str
    utc_offset_hours: float
    solar_geometry: str
    visible_fraction: float
    diffuse_fraction: float | None
    longwave: LongwaveConfiguration
    co2_ppm: float
    night_shortwave: str
    resample_step_seconds: int
    resample_state_method: str
    cold_start: ColdStartConfiguration
    provisional: dict[str, str]
    shortwave_partition: str = "fixed"

    def __post_init__(self):
        if isinstance(self.version, bool) or not isinstance(self.version, int):
            raise ChengConfigError("configuration version must be an integer")
        if self.version != CONFIG_VERSION:
            raise ChengConfigError(
                f"unsupported configuration version {self.version!r}; expected {CONFIG_VERSION}")
        if (isinstance(self.member_index, bool) or not isinstance(self.member_index, int)
                or self.member_index < 0):
            raise ChengConfigError("member_index must be a zero-based nonnegative integer")
        for name in ("forcing_directory", "surface_path", "domain_path", "parameter_path"):
            if not isinstance(getattr(self, name), Path):
                raise ChengConfigError(f"{name} must be a path")
        if self.forcing_files is not None:
            if isinstance(self.forcing_files, str) or not isinstance(self.forcing_files, (tuple, list)):
                raise ChengConfigError("paths.forcing_files must be a list of file names")
            files = tuple(_text(value, "paths.forcing_files[]") for value in self.forcing_files)
            if not files:
                raise ChengConfigError("paths.forcing_files must not be empty; omit it for the full archive")
            object.__setattr__(self, "forcing_files", files)
        if not isinstance(self.site, SiteCoordinates):
            raise ChengConfigError("site must be a SiteCoordinates selection")
        if not isinstance(self.longwave, LongwaveConfiguration):
            raise ChengConfigError("longwave must be a LongwaveConfiguration policy")
        if not isinstance(self.cold_start, ColdStartConfiguration):
            raise ChengConfigError("cold_start must be a ColdStartConfiguration")
        if not isinstance(self.provisional, dict):
            raise ChengConfigError("provisional must be a JSON object of explicit notes")
        provisional = {}
        for key, value in self.provisional.items():
            provisional[_text(key, "provisional key")] = _text(value, f"provisional.{key}")
        object.__setattr__(self, "provisional", provisional)
        step = _integer(self.resample_step_seconds, "resampling.step_seconds", minimum=1)
        if step > 3600 or 3600 % step:
            raise ChengConfigError(
                "resampling.step_seconds must be a positive integer divisor of 3600")
        if self.resample_state_method not in ("hold", "linear", "archive_lag"):
            raise ChengConfigError("resampling.state_method must be hold, linear or archive_lag")
        if self.resample_state_method == "archive_lag" and (
                self.forcing_files is not None or step != 1800):
            raise ChengConfigError("archive_lag requires the full archive and 1800 s records")
        # Validate the complete atmospheric policy through the accepted adapter.
        try:
            self.policy()
        except ValueError as error:
            raise ChengConfigError(str(error)) from error

    def policy(self) -> ForcingPolicy:
        """Return the existing explicit forcing policy for this configuration."""
        return ForcingPolicy(
            clock_basis=self.clock_basis,
            utc_offset_hours=self.utc_offset_hours,
            solar_geometry=self.solar_geometry,
            visible_fraction=self.visible_fraction,
            diffuse_fraction=self.diffuse_fraction,
            shortwave_partition=self.shortwave_partition,
            longwave=self.longwave.policy,
            longwave_constant=self.longwave.constant_wm2,
            co2_ppm=self.co2_ppm,
            night_shortwave=self.night_shortwave,
        )

    def to_mapping(self) -> dict:
        """Return a JSON-serializable representation suitable for versioning."""
        paths = {
            "forcing_directory": str(self.forcing_directory),
            "surface": str(self.surface_path),
            "domain": str(self.domain_path),
            "parameters": str(self.parameter_path),
        }
        if self.forcing_files is not None:
            paths["forcing_files"] = list(self.forcing_files)
        return {
            "version": self.version,
            "member_index": self.member_index,
            "paths": paths,
            "site": asdict(self.site),
            "atmosphere": {
                "clock_basis": self.clock_basis,
                "utc_offset_hours": self.utc_offset_hours,
                "solar_geometry": self.solar_geometry,
                "visible_fraction": self.visible_fraction,
                **({"diffuse_fraction": self.diffuse_fraction}
                   if self.shortwave_partition == "fixed"
                   else {"shortwave_partition": self.shortwave_partition}),
                "longwave": asdict(self.longwave),
                "co2_ppm": self.co2_ppm,
                "night_shortwave": self.night_shortwave,
            },
            "resampling": {
                "step_seconds": self.resample_step_seconds,
                "state_method": self.resample_state_method,
            },
            "cold_start": {
                "state_archived": self.cold_start.state_archived,
                "source": self.cold_start.source,
                "assumptions": list(self.cold_start.assumptions),
            },
            "provisional": dict(self.provisional),
        }


def config_from_mapping(data, *, base_dir=None) -> ChengReplayConfig:
    """Validate a JSON-style configuration object.

    Relative paths are resolved against ``base_dir`` when supplied. Every
    atmospheric, resampling, cold-start, and provisional declaration is
    required; no historical value is defaulted or inferred.
    """
    data = _object(data, "configuration")
    _check_keys(data, {
        "version", "member_index", "paths", "site", "atmosphere",
        "resampling", "cold_start", "provisional",
    }, set(), "configuration")

    paths = _object(data["paths"], "paths")
    _check_keys(paths, {"forcing_directory", "surface", "domain", "parameters"},
                {"forcing_files"}, "paths")
    forcing_files = paths.get("forcing_files")
    if forcing_files is not None:
        if isinstance(forcing_files, str) or not isinstance(forcing_files, (list, tuple)):
            raise ChengConfigError("paths.forcing_files must be a list of file names")
        forcing_files = tuple(_text(value, "paths.forcing_files[]")
                              for value in forcing_files)

    site = _object(data["site"], "site")
    _check_keys(site, {"latitude", "longitude"}, {"tolerance_degrees"}, "site")
    site_selection = SiteCoordinates(
        _number(site["latitude"], "site.latitude", minimum=-90.0, maximum=90.0),
        _number(site["longitude"], "site.longitude"),
        (_number(site["tolerance_degrees"], "site.tolerance_degrees", positive=True)
         if "tolerance_degrees" in site else 1e-3),
    )

    atmosphere = _object(data["atmosphere"], "atmosphere")
    _check_keys(atmosphere, {
        "clock_basis", "utc_offset_hours", "solar_geometry", "visible_fraction",
        "longwave", "co2_ppm", "night_shortwave",
    }, {"diffuse_fraction", "shortwave_partition"}, "atmosphere")
    longwave = _object(atmosphere["longwave"], "atmosphere.longwave")
    _check_keys(longwave, {"policy"}, {"constant_wm2"}, "atmosphere.longwave")
    longwave_selection = LongwaveConfiguration(
        _text(longwave["policy"], "atmosphere.longwave.policy"),
        (_number(longwave["constant_wm2"], "atmosphere.longwave.constant_wm2", minimum=0.0)
         if longwave.get("constant_wm2") is not None else None),
    )

    resampling = _object(data["resampling"], "resampling")
    _check_keys(resampling, {"step_seconds", "state_method"}, set(), "resampling")

    cold_start = _object(data["cold_start"], "cold_start")
    _check_keys(cold_start, {"state_archived", "source", "assumptions"}, set(), "cold_start")
    if not isinstance(cold_start["assumptions"], (list, tuple)):
        raise ChengConfigError("cold_start.assumptions must be a list")
    cold_start_selection = ColdStartConfiguration(
        cold_start["state_archived"],
        _text(cold_start["source"], "cold_start.source"),
        tuple(_text(value, "cold_start.assumptions[]")
              for value in cold_start["assumptions"]),
    )

    provisional = _object(data["provisional"], "provisional")

    return ChengReplayConfig(
        version=_integer(data["version"], "version"),
        member_index=_integer(data["member_index"], "member_index", minimum=0),
        forcing_directory=_path(paths["forcing_directory"], "paths.forcing_directory", base_dir),
        forcing_files=forcing_files,
        surface_path=_path(paths["surface"], "paths.surface", base_dir),
        domain_path=_path(paths["domain"], "paths.domain", base_dir),
        parameter_path=_path(paths["parameters"], "paths.parameters", base_dir),
        site=site_selection,
        clock_basis=_text(atmosphere["clock_basis"], "atmosphere.clock_basis"),
        utc_offset_hours=_number(atmosphere["utc_offset_hours"], "atmosphere.utc_offset_hours",
                                 minimum=-14.0, maximum=14.0),
        solar_geometry=_text(atmosphere["solar_geometry"], "atmosphere.solar_geometry"),
        visible_fraction=_number(atmosphere["visible_fraction"], "atmosphere.visible_fraction",
                                 minimum=0.0, maximum=1.0),
        diffuse_fraction=(
            _number(atmosphere["diffuse_fraction"], "atmosphere.diffuse_fraction",
                    minimum=0.0, maximum=1.0)
            if "diffuse_fraction" in atmosphere else None),
        shortwave_partition=_text(atmosphere.get("shortwave_partition", "fixed"),
                                  "atmosphere.shortwave_partition"),
        longwave=longwave_selection,
        co2_ppm=_number(atmosphere["co2_ppm"], "atmosphere.co2_ppm", positive=True),
        night_shortwave=_text(atmosphere["night_shortwave"], "atmosphere.night_shortwave"),
        resample_step_seconds=_integer(resampling["step_seconds"], "resampling.step_seconds",
                                       minimum=1),
        resample_state_method=_text(resampling["state_method"], "resampling.state_method"),
        cold_start=cold_start_selection,
        provisional=provisional,
    )


def load_config(path) -> ChengReplayConfig:
    """Load and validate a versioned JSON configuration file."""
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"configuration file not found: {source}")
    try:
        data = json.loads(source.read_text())
    except json.JSONDecodeError as error:
        raise ChengConfigError(f"configuration is not valid JSON: {error}") from error
    return config_from_mapping(data, base_dir=source.parent)


def _archive_names():
    """Monthly archive names implied by the confirmed forcing cycle bounds."""
    cycle = cheng_cycles()[0]
    return frozenset(
        f"{year}-{month:02d}.nc"
        for year in range(cycle.forcing_start_year, cycle.forcing_stop_year)
        for month in range(1, 13)
    )


def resolve_forcing_paths(config: ChengReplayConfig) -> tuple[Path, ...]:
    """Resolve an explicit file subset or the complete 2003--2016 archive."""
    directory = config.forcing_directory
    if not directory.is_dir():
        raise ChengConfigError(f"forcing directory not found: {directory}")
    if config.forcing_files is None:
        expected = _archive_names()
        entries = {path.name for path in directory.iterdir()
                   if path.is_file() and path.suffix == ".nc"}
        missing = sorted(expected - entries)
        extra = sorted(entries - expected)
        if missing or extra:
            detail = []
            if missing:
                detail.append(f"missing: {', '.join(missing)}")
            if extra:
                detail.append(f"unexpected: {', '.join(extra)}")
            raise ChengConfigError("forcing archive is incomplete or has unexpected files ("
                                   + "; ".join(detail) + ")")
        return tuple(directory / name for name in sorted(expected))

    paths = []
    for item in config.forcing_files:
        path = Path(item).expanduser()
        if not path.is_absolute():
            path = directory / path
        path = path.resolve()
        if not path.is_file():
            raise ChengConfigError(f"forcing file not found: {path}")
        if path in paths:
            raise ChengConfigError(f"forcing file selected more than once: {path}")
        paths.append(path)
    return tuple(sorted(paths, key=lambda path: path.name))


@dataclass(frozen=True)
class SelectedParameterRow:
    """One positional CSV row, with mapping limits kept separate."""

    member_index: int
    names: tuple[str, ...]
    values: np.ndarray
    unresolved_columns: tuple[str, ...]
    selection_basis: str
    history_mapping: str
    ctsm_mapping: str
    root_pair_labels: str
    metadata: dict

    def as_dict(self) -> dict[str, float]:
        return {name: float(value) for name, value in zip(self.names, self.values)}


def select_parameter_row(table: ParameterTable, member_index: int) -> SelectedParameterRow:
    """Select a zero-based archived row without implying history identity."""
    if isinstance(member_index, bool) or not isinstance(member_index, int) or member_index < 0:
        raise ChengConfigError("member_index must be a zero-based nonnegative integer")
    count = table.values.shape[0]
    if member_index >= count:
        raise ChengConfigError(
            f"member_index {member_index} is out of range for {count} archived parameter rows")
    values = np.array(table.values[member_index], dtype=np.float64, copy=True)
    values.setflags(write=False)
    return SelectedParameterRow(
        member_index=member_index,
        names=table.names,
        values=values,
        unresolved_columns=table.unresolved,
        selection_basis="positional zero-based row of the corrected-header CSV",
        history_mapping=table.metadata["member_ids"],
        ctsm_mapping="unresolved: CSV column application order and CTSM/FATES field mapping not proven",
        root_pair_labels=table.metadata["root_pair_labels"],
        metadata=dict(table.metadata),
    )


def _cycle_model_seconds(cycles):
    if not cycles:
        return ()
    origin = cycles[0].model_start_year
    return tuple(
        (float((cycle.model_start_year - origin) * 365 * 86400),
         float((cycle.model_stop_year - origin) * 365 * 86400))
        for cycle in cycles
    )


@dataclass(frozen=True)
class ChengReplayInputs:
    """Resolved inputs for the accepted adapters and existing replay schedule."""

    config: ChengReplayConfig
    forcing: ForcingSeries
    static: SiteStatic
    parameter_table: ParameterTable
    parameters: SelectedParameterRow
    policy: ForcingPolicy
    cycles: tuple[ForcingCycle, ...]
    manifest: dict

    @property
    def schedule(self) -> tuple[ForcingCycle, ...]:
        return self.cycles

    def cycle_bounds(self) -> tuple[tuple[float, float], ...]:
        """Model-calendar start/stop seconds inferred from the confirmed schedule."""
        return _cycle_model_seconds(self.cycles)

    def prepare(self, *, longwave=None, longwave_time=None, declination=None) -> PreparedForcing:
        """Prepare forcing and capture the identity of supplied longwave for restart."""
        digest = None
        if self.policy.longwave == "provided":
            if longwave is None or longwave_time is None:
                raise ChengConfigError("provided longwave requires values and centered timestamps")
            longwave = np.ascontiguousarray(longwave, dtype="<f8")
            if (longwave.shape != self.forcing.time.shape
                    or not np.array_equal(longwave_time, self.forcing.time)):
                raise ChengConfigError("longwave must align with the resampled forcing timestamps")
            if not np.all(np.isfinite(longwave) & (longwave >= 0)):
                raise ChengConfigError("longwave values must be finite and nonnegative")
            digest = sha256(longwave.tobytes()).hexdigest()
        elif longwave_time is not None:
            raise ChengConfigError("constant longwave does not accept supplied timestamps")
        prepared = prepare_forcing(self.forcing, self.policy, longwave=longwave,
                                   declination=declination)
        return PreparedForcing(prepared.fields, {
            **prepared.manifest,
            "replay_config": self.manifest,
            "provided_longwave_sha256": digest,
        })


def _verify_coordinates(label, latitude, longitude, site):
    if not site.matches(latitude, longitude):
        raise ChengConfigError(
            f"{label} coordinates ({float(latitude)}, {float(longitude)}) do not match "
            f"configured site ({site.latitude}, {site.longitude}) within "
            f"{site.tolerance_degrees} degrees")


def _verify_archive_coverage(series, cycles):
    if len(cycles) != 10 or sum(cycle.phase == "spinup" for cycle in cycles) != 9:
        raise ChengConfigError("unexpected Cheng spin-up/evaluation schedule")
    cycle = cycles[0]
    years = cycle.forcing_stop_year - cycle.forcing_start_year
    expected = years * 365 * 24
    if len(series.time) != expected:
        raise ChengConfigError(
            f"complete forcing archive has {len(series.time)} records; expected {expected}")
    if float(series.time[0]) != 1800.0 or float(series.time[-1]) != expected * 3600.0 - 1800.0:
        raise ChengConfigError("complete forcing archive has unexpected time coverage")


def build_replay_inputs(config: ChengReplayConfig) -> ChengReplayInputs:
    """Load and verify the archive, member row, site, and explicit policies.

    Returns input objects consumed by ``driver.forcing.prepare_forcing`` and the
    replay/monthly schedulers. It returns no initial state: cold-start
    reconstruction is outside this configuration package.
    """
    if not isinstance(config, ChengReplayConfig):
        raise ChengConfigError("build_replay_inputs requires a ChengReplayConfig")

    paths = resolve_forcing_paths(config)
    lagged = config.resample_state_method == "archive_lag"
    source_forcing = load_forcing(paths, humidity_from_rh=True) if lagged else load_forcing(paths)
    static = load_site_static(config.surface_path, config.domain_path)

    _verify_coordinates("static surface/domain", static.latitude, static.longitude, config.site)
    _verify_coordinates("forcing archive", source_forcing.latitude, source_forcing.longitude,
                        config.site)
    if (abs(static.latitude - source_forcing.latitude) > config.site.tolerance_degrees
            or abs((static.longitude - source_forcing.longitude + 180.0) % 360.0 - 180.0)
            > config.site.tolerance_degrees):
        raise ChengConfigError(
            "static surface/domain and forcing archive coordinates disagree")

    table = load_parameter_table(config.parameter_path)
    parameters = select_parameter_row(table, config.member_index)
    policy = config.policy()
    cycles = cheng_cycles()

    complete = {path.name for path in paths} == _archive_names()
    if complete:
        _verify_archive_coverage(source_forcing, cycles)
    else:
        cycles = ()

    forcing = resample_forcing(
        source_forcing, config.resample_step_seconds,
        state_method="hold" if lagged else config.resample_state_method,
    )
    if lagged:
        forcing = replace(forcing,
            fields={name: np.roll(value, 1) for name, value in forcing.fields.items()},
            metadata={**forcing.metadata, "state_interpolation": "archive_lag",
                      "forcing_lag_seconds": 1800, "humidity_source": "RH/TBOT/PSRF"})

    manifest = {
        "version": config.version,
        "configuration_only": True,
        "historical_replay": False,
        "historical_replay_note": (
            "Inputs and explicit policies only; no archived restart, cold state, "
            "or historical value is reconstructed."
        ),
        "source": {
            "forcing_directory": str(config.forcing_directory),
            "forcing_files": [path.name for path in paths],
            "forcing_paths": [str(path) for path in paths],
            "surface": str(config.surface_path),
            "domain": str(config.domain_path),
            "parameters": str(config.parameter_path),
        },
        "site": {
            "configured_latitude": config.site.latitude,
            "configured_longitude": config.site.longitude,
            "tolerance_degrees": config.site.tolerance_degrees,
            "resolved_latitude": float(static.latitude),
            "resolved_longitude": float(static.longitude),
            "forcing_latitude": float(source_forcing.latitude),
            "forcing_longitude": float(source_forcing.longitude),
            "verified": True,
            "surface_topography": static.topography,
        },
        "forcing": {
            "complete_archive": complete,
            "records": int(len(source_forcing.time)),
            "record_seconds": int(source_forcing.metadata["record_seconds"]),
            "calendar": source_forcing.metadata["calendar"],
            "time_units": source_forcing.metadata["time_units"],
            "archive_clock_basis": source_forcing.metadata["clock_basis"],
            "resampled_records": int(len(forcing.time)),
            "resample_step_seconds": config.resample_step_seconds,
            "resample_state_method": config.resample_state_method,
            "flux_interpolation": forcing.metadata.get("flux_interpolation"),
        },
        "parameter_selection": {
            "member_index": parameters.member_index,
            "selection_basis": parameters.selection_basis,
            "history_mapping": parameters.history_mapping,
            "ctsm_mapping": parameters.ctsm_mapping,
            "unresolved_columns": list(parameters.unresolved_columns),
            "root_pair_labels": parameters.root_pair_labels,
            "values": parameters.as_dict(),
        },
        "atmosphere": {
            **asdict(policy),
            "archive_clock_basis": source_forcing.metadata["clock_basis"],
            "clock_note": (
                "The archive has no clock-basis attribute; this configuration "
                "selects the basis explicitly."
            ),
            "longwave_note": (
                "The forcing archive supplies no longwave; the configured policy "
                "is an explicit choice, not an inferred historical value."
            ),
        },
        "resampling": {
            "step_seconds": config.resample_step_seconds,
            "state_method": config.resample_state_method,
        },
        "schedule": [asdict(cycle) for cycle in cycles],
        "cycle_model_seconds": [list(bounds) for bounds in _cycle_model_seconds(cycles)],
        "cold_start": {
            "state_archived": config.cold_start.state_archived,
            "state_supplied": False,
            "source": config.cold_start.source,
            "assumptions": list(config.cold_start.assumptions),
        },
        "provisional": dict(config.provisional),
        "unresolved": {
            "parameter_row_to_history_mapping": parameters.history_mapping,
            "ctsm_parameter_application": parameters.ctsm_mapping,
            "fmax_slope_columns": list(parameters.unresolved_columns),
            "root_pair_labels": parameters.root_pair_labels,
            "cold_start_defaults": (
                "Original restart and run-configuration artifacts are unavailable; "
                "only the pinned source and listed assumptions are recorded, and no "
                "initial state is fabricated."
            ),
            "longwave_construction": (
                "Historical longwave construction is unavailable; the configured "
                "policy is explicit and provisional."
            ),
            "clock_basis": (
                "The archive does not identify UTC versus local standard time; the "
                "configured basis is an explicit provisional selection."
            ),
            "solar_geometry": (
                "circular_365 is an approximation and does not reproduce the host "
                "orbital and interval-averaged zenith calculation."
            ),
        },
    }

    return ChengReplayInputs(config, forcing, static, table, parameters, policy, cycles, manifest)


__all__ = [
    "CONFIG_VERSION",
    "ChengConfigError",
    "SiteCoordinates",
    "LongwaveConfiguration",
    "ColdStartConfiguration",
    "ChengReplayConfig",
    "SelectedParameterRow",
    "ChengReplayInputs",
    "config_from_mapping",
    "load_config",
    "resolve_forcing_paths",
    "select_parameter_row",
    "build_replay_inputs",
]
