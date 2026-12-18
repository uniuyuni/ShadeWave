"""Pre-demosaic sensor evidence and explicit optional DNG noise-profile policy.

Metadata are observations or interpreted file fields, not calibrated physical
sensor properties. No RGB demosaic or GPU operation occurs here.
"""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import struct
from typing import Optional
import numpy as np

VERSION = '0.1.3'
DNG_PROFILE = 'DNG NoiseProfile (S,O), variance in DNG linear normalized domain'


def _tag(page, code):
    tag = page.tags.get(code)
    return None if tag is None else tag.value


def dng_noise_profile(path, raw_width, raw_height, *, geometry=None):
    """Read only a uniquely identified CFA RAW IFD; never fall back to preview.

    Requires optional tifffile. Data not uniquely attributable to a selected
    RAW IFD are unsupported, rather than silently taken from a thumbnail.
    """
    try:
        import tifffile
    except ImportError:
        return {
            'state': 'unsupported',
            'reason': 'optional tifffile not installed',
            'value': None
        }
    try:
        with tifffile.TiffFile(path) as tif:

            def walk(pages, depth=0):
                if depth > 8: raise ValueError('IFD nesting exceeds limit')
                for page in pages:
                    yield page
                    children = getattr(page, 'pages', None)
                    if children is not None:
                        yield from walk(children, depth + 1)

            pages = []
            for page in walk(tif.pages):
                pages.append(page)
                if len(pages) > 128:
                    raise ValueError('IFD count exceeds limit')
            if not pages or _tag(pages[0], 50706) is None:
                return {
                    'state': 'unsupported',
                    'reason': 'DNGVersion not found',
                    'value': None
                }
            candidates = [
                p for p in pages
                if int(p.imagewidth) == int(raw_width) and int(p.imagelength)
                == int(raw_height) and int(p.photometric) == 32803
                and not (int(_tag(p, 254) or 0) & 1)
            ]
            if len(candidates) != 1:
                return {
                    'state': 'unsupported',
                    'reason':
                    f'expected one full-resolution CFA RAW IFD, found {len(candidates)}',
                    'value': None
                }
            page = candidates[0]
            if any(
                    page.tags.get(code) is not None
                    and int(page.tags.get(code).count) > 64
                    for code in (50829, 33421, 33422, 50710)):
                return {
                    'state': 'unsupported',
                    'reason': 'geometry tag exceeds bounded size',
                    'value': None
                }
            if geometry is None:
                return {
                    'state': 'unsupported',
                    'reason':
                    'native CFA/active geometry required for unique RAW IFD verification',
                    'value': None
                }
            active = _tag(page, 50829)
            native_active = [
                geometry['top_margin'], geometry['left_margin'],
                geometry['top_margin'] + geometry['active_height'],
                geometry['left_margin'] + geometry['active_width']
            ]
            if active is None or list(active) != native_active:
                return {
                    'state': 'unsupported',
                    'reason':
                    'DNG ActiveArea missing or mismatches native RAW geometry',
                    'value': None
                }
            dims = _tag(page, 33421)
            pattern = _tag(page, 33422)
            plane_colours = _tag(page, 50710)
            native_pattern = geometry.get('raw_origin_pattern')
            if dims is None or pattern is None or plane_colours is None or native_pattern is None:
                return {
                    'state': 'unsupported',
                    'reason':
                    'CFA pattern, CFAPlaneColor or native pattern missing',
                    'value': None
                }
            colours = list(plane_colours) if isinstance(
                plane_colours,
                (bytes, bytearray)) else list(np.atleast_1d(plane_colours))
            indices = list(pattern) if isinstance(
                pattern, (bytes, bytearray)) else list(np.atleast_1d(pattern))
            dims = list(dims)
            if len(dims) != 2 or dims[0] <= 0 or dims[1] <= 0 or len(
                    indices) != dims[0] * dims[1] or any(i >= len(colours)
                                                         for i in indices):
                return {
                    'state': 'malformed',
                    'reason': 'invalid DNG CFA pattern',
                    'value': None
                }
            n = np.asarray(native_pattern)
            actual = np.asarray([colours[i] for i in indices]).reshape(dims)
            yy, xx = np.indices(n.shape)
            if not np.array_equal(actual[yy % dims[0], xx % dims[1]],
                                  np.where(n == 3, 1, n)):
                return {
                    'state': 'unsupported',
                    'reason':
                    'DNG CFA colour pattern mismatches native RAW pattern',
                    'value': None
                }
            tag = page.tags.get(51041)
            if tag is None:
                return {
                    'state': 'not_present',
                    'reason': 'NoiseProfile absent in selected RAW IFD',
                    'value': None
                }
            if int(tag.count) > 64:
                return {
                    'state': 'malformed',
                    'reason': 'NoiseProfile count exceeds limit',
                    'value': None
                }
            if int(tag.dtype) != 12:
                return {
                    'state': 'malformed',
                    'reason': 'NoiseProfile must have DOUBLE type',
                    'value': None
                }
            planes = _tag(page, 50710)
            if planes is None:
                return {
                    'state': 'unsupported',
                    'reason': 'CFAPlaneColor absent on selected RAW IFD',
                    'value': None
                }
            planes = list(planes) if isinstance(
                planes,
                (bytes,
                 bytearray)) else [int(x) for x in np.atleast_1d(planes)]
            values = np.asarray(tag.value, dtype=np.float64).reshape(-1)
            if not planes or len(values) not in (
                    2, 2 *
                    len(planes)) or not np.isfinite(values).all() or np.any(
                        values[::2] <= 0) or np.any(values[1::2] < 0):
                return {
                    'state': 'malformed',
                    'reason': 'NoiseProfile count or S/O coefficients invalid',
                    'value': None
                }
            domain = {}
            for code in (50713, 50714, 50715, 50716, 50717, 50829, 50712,
                         51008, 51009, 51022, 51089):
                dt = page.tags.get(code)
                if dt is None:
                    domain[str(code)] = {'state': 'not_present', 'value': None}
                    continue
                if code in (51008, 51009, 51022):
                    domain[str(code)] = {
                        'state': 'present_uninterpreted',
                        'count': int(dt.count)
                    }
                    continue
                if dt.count > 65536:
                    domain[str(code)] = {
                        'state': 'unsupported_size',
                        'count': int(dt.count)
                    }
                    continue
                raw = dt.value
                if isinstance(raw, (bytes, bytearray)): raw = list(raw)
                elif hasattr(raw, 'tolist'): raw = raw.tolist()
                elif isinstance(raw, tuple): raw = list(raw)
                domain[str(code)] = {'state': 'available', 'value': raw}
            return {
                'state':
                'available',
                'source':
                'DNG selected RAW IFD tag 51041',
                'units':
                'variance in DNG linear normalized domain, S*x+O',
                'value':
                values.reshape(-1, 2).tolist(),
                'cfa_plane_color':
                planes,
                'mapping_to_libraw_slots':
                None,
                'raw_ifd_offset':
                int(page.offset),
                'linear_domain_verified':
                False,
                'domain_tags':
                domain,
                'physical_shot_read_electrons':
                None,
                'reason':
                'profile is a file model; conversion to other domains needs verified scaling and plane mapping'
            }
    except (OSError, ValueError, TypeError, OverflowError, RecursionError,
            struct.error, tifffile.TiffFileError) as exc:
        return {
            'state': 'unsupported',
            'reason': f'TIFF metadata read failed: {type(exc).__name__}',
            'value': None
        }


def collect(raw, filepath: Optional[str] = None):
    """Join native unpacked metadata and optional selected-IFD DNG data."""
    native = deepcopy(raw.sensor_metadata)
    geom = native['geometry']
    dng = int(native.get('dng_version', 0))
    if dng and filepath is not None:
        profile = dng_noise_profile(filepath,
                                    geom['raw_width'],
                                    geom['raw_height'],
                                    geometry=geom)
    elif dng:
        profile = {
            'state': 'unsupported',
            'reason': 'no seekable file path supplied',
            'value': None
        }
    else:
        profile = {
            'state': 'not_applicable',
            'reason': 'LibRaw reports non-DNG input',
            'value': None
        }
    return {
        'version':
        VERSION,
        'native':
        native,
        'noise_profile':
        profile,
        'physical_calibration': {
            'spectral_sensitivity': None,
            'electron_conversion_gain': None,
            'full_well_electrons': None,
            'read_noise_electrons': None,
            'shot_noise_model': None
        },
        'calibration_state':
        'unknown',
        'source_note':
        'camera matrices and CFA slots are not spectral sensitivity; no G1/G2 averaging'
    }


def normalize_raw_dn(raw_dn, black_dn, normalization_maximum):
    """Black subtract without clipping; caller must supply verified spatial black."""
    raw = np.asarray(raw_dn, dtype=float)
    black = np.asarray(black_dn, dtype=float)
    maximum = float(normalization_maximum)
    if not np.isfinite(raw).all() or not np.isfinite(
            black).all() or not np.isfinite(maximum) or maximum <= 0:
        raise ValueError('invalid normalization inputs')
    try:
        return (raw - black) / maximum
    except ValueError as exc:
        raise ValueError('black levels do not broadcast to RAW') from exc


def model_variance(normalized_signal,
                   cfa,
                   *,
                   profile,
                   plane_for_slot,
                   scale,
                   wb,
                   linear_domain_verified=False):
    """DNG x -> z=k*x, then WB: Var(z*WB)=(k*S*z+k²*O)*WB².

    Caller supplies independently verified scale, plane mapping and nonlinear
    pipeline compatibility. No spatial black approximation is inferred.
    """
    if not linear_domain_verified or profile.get(
            'state') != 'available' or not profile.get(
                'linear_domain_verified', False):
        raise ValueError('DNG linear domain has not been verified')
    z = np.asarray(normalized_signal, dtype=float)
    c = np.asarray(cfa)
    mapping = np.asarray(plane_for_slot)
    gain = np.asarray(wb, dtype=float)
    k = float(scale)
    if z.shape != c.shape or c.dtype.kind not in 'iu' or np.any(
        (c < 0) | (c > 3)) or mapping.shape != (
            4, ) or mapping.dtype.kind not in 'iu' or gain.shape != (
                4, ) or not np.isfinite(z).all() or np.any(
                    z < 0) or not np.isfinite(gain).all() or np.any(
                        gain <= 0) or not np.isfinite(k) or k <= 0:
        raise ValueError('invalid signal, CFA, scale, plane mapping or WB')
    coeff = np.asarray(profile['value'], dtype=float)
    if coeff.ndim != 2 or coeff.shape[1] != 2 or not np.isfinite(coeff).all(
    ) or np.any(coeff[:, 0] <= 0) or np.any(coeff[:, 1] < 0):
        raise ValueError('invalid profile')
    if len(coeff) == 1: index = np.zeros_like(c)
    else:
        if np.any((mapping < 0) | (mapping >= len(coeff))):
            raise ValueError('unmapped CFA slot')
        index = mapping[c]
    out = (k * coeff[index, 0] * z + k * k * coeff[index, 1]) * gain[c]**2
    if np.any(~np.isfinite(out)) or np.any(out < 0):
        raise ValueError('variance is invalid for supplied signal')
    return {
        'variance':
        out,
        'state':
        'empirical',
        'units':
        'WB-adjusted normalized RAW squared',
        'source':
        DNG_PROFILE,
        'assumptions':
        'verified linear mapping; independent per-site variance only; not electron noise calibration'
    }


from dataclasses import dataclass


@dataclass(frozen=True)
class PhysicalCalibration:
    """External, unit-explicit calibration; unspecified values remain unknown."""
    spectral_sensitivity: Optional[dict] = None
    electron_conversion_gain: Optional[float] = None  # electrons per DN
    full_well_electrons: Optional[float] = None
    read_noise_electrons: Optional[float] = None
    shot_noise_model: Optional[dict] = None
    source: Optional[str] = None


def collect_path(filepath):
    """Unpack metadata with no image acceleration; attach optional DNG profile."""
    import libraw_enhanced
    native = libraw_enhanced.read_sensor_metadata(str(filepath))

    class Snapshot:
        sensor_metadata = native

    return collect(Snapshot(), str(filepath))


def to_highlight_observation(mosaic,
                             cfa,
                             valid,
                             relative_weight,
                             *,
                             profile=None,
                             plane_for_slot=None,
                             scale=None,
                             linear_domain_verified=False,
                             slot_count=3,
                             clipped=None):
    """Construct explicitly three- or four-slot CFA observation evidence.

 DNG coefficients are transformed to *pre*-WB model variance, and are marked
 empirical rather than sensor calibrated. The adapter requires explicit opt-in.
 """
    from scripts.highlight_evidence import ObservationEvidence
    c = np.asarray(cfa)
    valid = np.asarray(valid)
    variance = None
    state = 'unknown'
    if profile is not None:
        if plane_for_slot is None or scale is None:
            raise ValueError(
                'verified plane mapping and domain scale are required')
        variance = model_variance(
            mosaic,
            c,
            profile=profile,
            plane_for_slot=plane_for_slot,
            scale=scale,
            wb=np.ones(4),
            linear_domain_verified=linear_domain_verified)['variance']
        state = 'empirical'
    clipped = ~valid if clipped is None else np.asarray(clipped)
    return ObservationEvidence(np.asarray(mosaic), c, valid, clipped,
                               np.asarray(relative_weight), variance, state,
                               slot_count=slot_count)


def cfa_crop_pattern(raw_origin_pattern, top, left, height, width):
    """Crop an explicitly raw-origin 4-slot CFA pattern without green merging."""
    pattern = np.asarray(raw_origin_pattern)
    if pattern.ndim != 2 or not pattern.size or pattern.dtype.kind not in 'iu' or np.any(
        (pattern < 0) | (pattern > 3)) or min(top, left, height, width) < 0:
        raise ValueError('invalid CFA pattern or crop')
    yy, xx = np.indices((height, width))
    return pattern[(yy + top) % pattern.shape[0],
                   (xx + left) % pattern.shape[1]]


def resolve_sensor_calibration(evidence,
                               supplied=None,
                               *,
                               expected_scope=None):
    """Validate a supplied calibration against an independently specified scope.

 The SHA256 is over canonical JSON of all supplied fields except sha256. A
 missing domain descriptor prevents calibrated use; file data remain candidates.
 """
    import hashlib, json
    candidates = []
    native = evidence['native']
    geo = native['geometry']
    capture = native['capture']
    profile = evidence['noise_profile']
    if supplied is not None:
        required = ('id', 'version', 'sha256', 'make', 'model', 'iso',
                    'raw_mode', 'domain', 'black_reference', 'normalization',
                    'plane_labels', 'coefficients', 'units', 'source',
                    'temperature_conditions')
        scope_fields = ('raw_mode', 'domain', 'black_reference',
                        'normalization', 'plane_labels', 'units',
                        'temperature_conditions')
        missing = [
            k for k in required if k not in supplied or supplied[k] is None
        ]
        reason = None
        if missing: reason = 'missing fields: ' + ', '.join(missing)
        elif supplied['make'] != geo.get(
                'camera_make') or supplied['model'] != geo.get('camera_model'):
            reason = 'camera make/model mismatch'
        elif capture.get('iso_speed'
                         ) is None or supplied['iso'] != capture['iso_speed']:
            reason = 'ISO mismatch or unavailable'
        elif expected_scope is None or any(
                k not in expected_scope or expected_scope[k] is None
                for k in scope_fields):
            reason = 'independent expected domain scope unavailable'
        elif any(supplied[k] != expected_scope[k] for k in scope_fields):
            reason = 'calibration domain or acquisition scope mismatch'
        else:
            try:
                payload = {k: v for k, v in supplied.items() if k != 'sha256'}
                encoded = json.dumps(payload,
                                     sort_keys=True,
                                     separators=(',', ':'),
                                     allow_nan=False).encode()
                actual = hashlib.sha256(encoded).hexdigest()
                a = np.asarray(supplied['coefficients'], dtype=float)
                if actual != supplied['sha256'].lower():
                    reason = 'calibration payload hash mismatch'
                elif a.size == 0 or a.ndim != 2 or a.shape[
                        1] != 2 or not np.isfinite(a).all() or np.any(
                            a[:, 0] <= 0) or np.any(a[:, 1] < 0):
                    reason = 'invalid coefficients'
                elif len(supplied['plane_labels']) != len(a):
                    reason = 'plane labels mismatch'
            except (TypeError, ValueError, AttributeError):
                reason = 'invalid calibration payload'
        candidates.append({
            'source': 'supplied',
            'state': 'eligible' if reason is None else 'unsupported',
            'reason': reason
        })
        if reason is None:
            return {
                'state':
                'sensor_calibrated',
                'model':
                deepcopy(supplied),
                'candidates':
                candidates,
                'reason':
                'supplied calibration matches independently provided scope and payload hash; provenance is caller supplied'
            }
    candidates.append({
        'source':
        'file_dng_profile',
        'state':
        profile.get('state'),
        'reason':
        'domain and plane mapping not independently verified'
        if profile.get('state') == 'available' else profile.get('reason')
    })
    return {
        'state': 'unknown',
        'model': None,
        'candidates': candidates,
        'reason': 'no verified compatible calibration'
    }


def observation_from_sensor_maps(maps, normalization_maximum, *,
                                 censor_evidence=None,
                                 use_relative_candidates=False, slot_count=4):
    """Bridge raw sensor maps to pre-WB CFA evidence, without inventing noise.

    The relative policy is an explicit assumption, not verified saturation or a
    physical confidence. Invalid sites and censor candidates remain distinct.
    """
    from scripts.highlight_evidence import ObservationEvidence

    raw = np.asarray(maps['raw_dn'])
    cfa = np.asarray(maps['cfa'])
    if raw.ndim != 2 or not raw.size or cfa.shape != raw.shape:
        raise ValueError('RAW and CFA must be matching nonempty 2D arrays')
    shape = raw.shape
    def boolean(key):
        value = np.asarray(maps[key])
        if value.shape != shape or value.dtype.kind != 'b':
            raise ValueError(f'{key} must be a matching boolean mask')
        return value
    active = boolean('active')
    measured = boolean('measured')
    saturated = boolean('saturated')
    strict_valid = boolean('observation_valid')
    optical_mask = boolean('optically_masked')
    if np.any(strict_valid & (~measured | ~active | optical_mask)):
        raise ValueError('sensor map validity contradicts measurement geometry')
    if maps.get('variance') is not None or maps.get('noise_state') != 'unknown':
        raise ValueError('noise variance/domain is not supported by this bridge')
    maximum = float(normalization_maximum)
    if not np.isfinite(maximum) or maximum <= 0:
        raise ValueError('normalization_maximum must be positive and finite')
    black = maps.get('black_level')
    if black is None:
        raise ValueError('reported black level is unavailable')
    black = np.asarray(black, dtype=np.float64)
    if black.shape != shape or not np.isfinite(black[active]).all():
        raise ValueError('black level must be finite at active sites')
    if not np.isfinite(raw[active]).all():
        raise ValueError('RAW values must be finite at active sites')
    if not isinstance(use_relative_candidates, (bool, np.bool_)):
        raise ValueError('use_relative_candidates must be boolean')
    if censor_evidence is None:
        candidates = boolean('reported_saturation_candidate')
        known = None
        sources = [{'name': 'libraw_reported_white_candidate',
                    'state': 'relative', 'source': 'unpack metadata maximum'}]
    else:
        candidates = np.asarray(censor_evidence['candidate_union'])
        known = np.asarray(censor_evidence['censor_known'])
        if (candidates.shape != shape or known.shape != shape or
                candidates.dtype.kind != 'b' or known.dtype.kind != 'b' or
                np.any(candidates & ~known)):
            raise ValueError('invalid combined censor evidence')
        sources = censor_evidence.get('sources')
        states = ('unknown', 'relative', 'empirical', 'sensor_calibrated')
        if (not isinstance(sources, list) or not sources or
                any(not isinstance(s, dict) or not isinstance(s.get('name'), str) or
                    not s['name'].strip() or not isinstance(s.get('source'), str) or
                    not s['source'].strip() or s.get('state') not in states for s in sources) or
                len({s['name'] for s in sources}) != len(sources)):
            raise ValueError('invalid censor source/state provenance')
        if 'disagreement' in censor_evidence:
            disagreement = np.asarray(censor_evidence['disagreement'])
            if disagreement.shape != shape or disagreement.dtype.kind != 'b':
                raise ValueError('invalid censor disagreement mask')
    clipped = saturated | candidates
    if use_relative_candidates:
        if maps.get('optical_mask_known') is not True:
            raise ValueError('relative policy requires known optical mask geometry')
        valid = measured & active & ~optical_mask & ~clipped
        policy = 'relative_candidate_exclusion'
    else:
        valid = strict_valid & ~clipped
        if known is not None:
            valid &= known
        policy = 'strict_sensor_map_and_known_candidates'
    mosaic = (raw.astype(np.float64) - black) / maximum
    observation = ObservationEvidence(mosaic, cfa, valid, clipped,
                                      valid.astype(np.float32), slot_count=slot_count)
    provenance = {
        'policy': policy,
        'normalization_maximum': maximum,
        'input_units': 'unpacked RAW DN and LibRaw-reported black DN',
        'output_units': 'black-subtracted pre-WB normalized RAW',
        'slot_count': slot_count,
        'censor_sources': deepcopy(sources),
        'noise_state': 'unknown',
        'censor_known_is_not_promoted': True,
        'assumption': ('relative candidate exclusion does not establish physical saturation'
                       if use_relative_candidates else
                       'strict eligibility follows sensor map and known censor evidence'),
    }
    return {'observation': observation, 'provenance': provenance}
