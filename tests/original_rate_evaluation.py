"""
`rate_evaluation` copied verbatim from the original script (Monte_carlo_correlator_v2.py),
kept here only as the reference for tests/test_equivalence.py.
"""
import numpy as np
from math import log
from statistics import NormalDist


def rate_evaluation(
    TOA,
    N,
    Tstart,
    Tstop,
    T_90_start,
    T_90_stop,
    zero_count_sigma=1.0,
):
    
    """
    Costruisce una curva continua usando bin di N fotoni nuovi.

    Returns
    -------
    curve_rates : numpy.ndarray
    curve_times : numpy.ndarray
    """

    tolerance = 1e-12

    # -------------------------------------------------
    # INPUT
    # -------------------------------------------------
    toa = np.asarray(TOA, dtype=float)

    if toa.ndim != 1:
        raise ValueError("TOA must be one-dimensional")

    if not np.all(np.isfinite(toa)):
        raise ValueError("TOA contains NaN or infinite values")

    if not isinstance(N, (int, np.integer)) or N <= 0:
        raise ValueError("N must be a positive integer")

    Tstart = float(Tstart)
    Tstop = float(Tstop)

    if not np.isfinite(Tstart) or not np.isfinite(Tstop):
        raise ValueError("Tstart and Tstop must be finite")

    if Tstop <= Tstart:
        raise ValueError("Tstop must be greater than Tstart")

    if not np.isfinite(zero_count_sigma):
        raise ValueError("zero_count_sigma must be finite")

    if zero_count_sigma <= 0:
        raise ValueError(
            "zero_count_sigma must be greater than zero"
        )

    # Considera solo i fotoni dentro la finestra temporale.
    toa = np.sort(
        toa[
            (toa >= Tstart)
            & (toa <= Tstop)
        ]
    )

    photon_count = toa.size
    

    confidence_level = NormalDist().cdf(
        zero_count_sigma
    )

    expected_counts_upper_limit = -log(
        1.0 - confidence_level
    )

    # -------------------------------------------------
    # ZERO FOTONI
    # -------------------------------------------------
    if photon_count == 0:
        rate = (
            expected_counts_upper_limit
            / (Tstop - Tstart)
        )

        curve_rates = np.array(
            [rate, rate],
            dtype=float,
        )

        curve_times = np.array(
            [Tstart, Tstop],
            dtype=float,
        )

        return curve_rates, curve_times

    # -------------------------------------------------
    # UN SOLO FOTONE
    # -------------------------------------------------
    if photon_count == 1:
        
        T_90_start = float(T_90_start)
        T_90_stop = float(T_90_stop)

        if (
            not np.isfinite(T_90_start)
            or not np.isfinite(T_90_stop)
        ):
            raise ValueError(
                "T_90_start and T_90_stop must be finite"
            )

        t90 = T_90_stop - T_90_start

        if t90 <= tolerance:
            raise ValueError(
                "T_90_stop must be greater than T_90_start"
            )

        photon_time = float(toa[0])

        # Rate associato all'unico fotone.
        central_rate = 1.0 / t90

        # Il triangolo ha larghezza totale T90 ed è centrato
        # esattamente sul tempo del fotone.
        triangle_left = photon_time - t90 / 2.0
        triangle_right = photon_time + t90 / 2.0

        # Protezione rispetto alla finestra osservativa.
        triangle_left = max(
            Tstart,
            triangle_left,
        )

        triangle_right = min(
            Tstop,
            triangle_right,
        )

        # Intervalli senza fotoni ai due lati del triangolo.
        left_zero_duration = (
            triangle_left - Tstart
        )

        right_zero_duration = (
            Tstop - triangle_right
        )

        # Upper limit sinistro.
        if left_zero_duration > tolerance:
            raw_left_upper_limit = (
                expected_counts_upper_limit
                / left_zero_duration
            )
        else:
            raw_left_upper_limit = 0.0

        # Upper limit destro.
        if right_zero_duration > tolerance:
            raw_right_upper_limit = (
                expected_counts_upper_limit
                / right_zero_duration
            )
        else:
            raw_right_upper_limit = 0.0

        # Controllo delle due code rispetto al rate nel T90.
        # Con un solo fotone il rate medio nel T90 coincide con 1/T90.
        left_tail_is_high = (
            raw_left_upper_limit >= central_rate
        )
        right_tail_is_high = (
            raw_right_upper_limit >= central_rate
        )

        if left_tail_is_high and right_tail_is_high:
            # Entrambe le code sono troppo alte. A queste energie
            # assumiamo fondo trascurabile e imponiamo un livello
            # molto più basso del rate nel T90.
            low_tail_rate = 0.01 * central_rate
            left_upper_limit = low_tail_rate
            right_upper_limit = low_tail_rate

        elif left_tail_is_high:
            # Solo la coda sinistra è troppo alta:
            # usa il valore basso della coda destra.
            left_upper_limit = raw_right_upper_limit
            right_upper_limit = raw_right_upper_limit

        elif right_tail_is_high:
            # Solo la coda destra è troppo alta:
            # usa il valore basso della coda sinistra.
            left_upper_limit = raw_left_upper_limit
            right_upper_limit = raw_left_upper_limit

        else:
            left_upper_limit = raw_left_upper_limit
            right_upper_limit = raw_right_upper_limit
        common_upper_limit = min(
            left_upper_limit,
            right_upper_limit,
        )

        left_upper_limit = common_upper_limit
        right_upper_limit = common_upper_limit
        curve_times = []
        curve_rates = []

        def add_single_photon_point(time, rate):
            """
            Aggiunge un punto evitando coordinate temporali duplicate.
            """
            time = float(time)
            rate = float(rate)

            if (
                curve_times
                and np.isclose(
                    time,
                    curve_times[-1],
                    atol=tolerance,
                    rtol=0.0,
                )
            ):
                curve_rates[-1] = rate
                return

            curve_times.append(time)
            curve_rates.append(rate)

        # Plateau sinistro all'upper limit.
        add_single_photon_point(
            Tstart,
            left_upper_limit,
        )

        add_single_photon_point(
            triangle_left,
            left_upper_limit,
        )

        # Vertice del triangolo esattamente sul fotone.
        add_single_photon_point(
            photon_time,
            central_rate,
        )

        # Discesa verso l'upper limit destro.
        add_single_photon_point(
            triangle_right,
            right_upper_limit,
        )

        add_single_photon_point(
            Tstop,
            right_upper_limit,
        )

        curve_times = np.asarray(
            curve_times,
            dtype=float,
        )

        curve_rates = np.asarray(
            curve_rates,
            dtype=float,
        )
        if not np.isclose(curve_times[0], Tstart, atol=tolerance, rtol=0.0):
            raise RuntimeError("The light curve does not start at Tstart")

        if not np.isclose(curve_times[-1], Tstop, atol=tolerance, rtol=0.0):
            raise RuntimeError("The light curve does not end at Tstop")

        return curve_rates, curve_times

    # -------------------------------------------------
    # BIN FISICI
    # -------------------------------------------------
    rates = []
    centroids = []
    right_edges = []
    bin_types = []

    photon_index = 0
    interval_start = Tstart

    while photon_index + N <= photon_count:
        window = toa[
            photon_index:
            photon_index + N
        ]

        interval_end = float(window[-1])
        duration = interval_end - interval_start

        if duration <= tolerance:
            raise ValueError(
                "A complete bin has a non-positive duration. "
                f"Interval: [{interval_start}, {interval_end}], "
                f"photons: {window.tolist()}"
            )

        rates.append(
            float(N / duration)
        )

        centroids.append(
            float(np.mean(window))
        )

        right_edges.append(
            interval_end
        )

        bin_types.append(
            "complete"
        )

        # Il fotone separatore non viene contato di nuovo.
        interval_start = interval_end
        photon_index += N

    remaining_photons = (
        photon_count - photon_index
    )

    # -------------------------------------------------
    # BIN FINALE PARZIALE
    # -------------------------------------------------
    if remaining_photons > 0:
        window = toa[photon_index:]

        duration = Tstop - interval_start

        if duration <= tolerance:
            raise ValueError(
                "The final partial bin has a "
                "non-positive duration"
            )

        rates.append(
            float(
                remaining_photons / duration
            )
        )

        centroids.append(
            float(np.mean(window))
        )

        right_edges.append(
            float(Tstop)
        )

        bin_types.append(
            "partial"
        )

    # -------------------------------------------------
    # INTERVALLO FINALE CON ZERO FOTONI
    # -------------------------------------------------
    elif interval_start < Tstop - tolerance:
        duration = Tstop - interval_start

        upper_limit_rate = (
            expected_counts_upper_limit
            / duration
        )

        rates.append(
            float(upper_limit_rate)
        )

        # Non è un centroide fotonico: è solo il punto
        # rappresentativo dell'intervallo vuoto.
        centroids.append(
            float(
                0.5 * (interval_start + Tstop)
            )
        )

        right_edges.append(
            float(Tstop)
        )

        bin_types.append(
            "upper_limit"
        )

    rates = np.asarray(
        rates,
        dtype=float,
    )

    centroids = np.asarray(
        centroids,
        dtype=float,
    )

    right_edges = np.asarray(
        right_edges,
        dtype=float,
    )

    # -------------------------------------------------
    # TRANSIZIONI CON DELTA
    # -------------------------------------------------
    transitions = []

    for i in range(rates.size - 1):
        left_rate = float(rates[i])
        right_rate = float(rates[i + 1])

        left_centroid = float(centroids[i])
        right_centroid = float(centroids[i + 1])

        boundary = float(right_edges[i])

        if N == 1 and bin_types[i] != "upper_limit":
            if i == 0:
                previous_reference = Tstart
            else:
                previous_reference = float(
                    centroids[i - 1]
                )

            distance_left = (
                left_centroid
                - previous_reference
            )

            distance_right = (
                right_centroid
                - left_centroid
            )

        else:
            distance_left = (
                boundary
                - left_centroid
            )

            distance_right = (
                right_centroid
                - boundary
            )

        distance_left = max(
            0.0,
            distance_left,
        )

        distance_right = max(
            0.0,
            distance_right,
        )

        delta = min(
            distance_left,
            distance_right,
        )

        if left_rate < right_rate:
            start_time = boundary - delta
            start_rate = left_rate

            end_time = right_centroid
            end_rate = right_rate

            direction = "increasing"

        elif left_rate > right_rate:
            start_time = left_centroid
            start_rate = left_rate

            end_time = boundary + delta
            end_rate = right_rate

            direction = "decreasing"

        else:
            start_time = boundary
            start_rate = left_rate

            end_time = boundary
            end_rate = right_rate

            direction = "constant"

        start_time = float(
            np.clip(
                start_time,
                Tstart,
                Tstop,
            )
        )

        end_time = float(
            np.clip(
                end_time,
                Tstart,
                Tstop,
            )
        )

        transitions.append(
            {
                "start_time": start_time,
                "start_rate": start_rate,
                "end_time": end_time,
                "end_rate": end_rate,
                "direction": direction,
            }
        )

    # -------------------------------------------------
    # COSTRUZIONE DELLA CURVA
    # -------------------------------------------------
    curve_times = [Tstart]
    curve_rates = [float(rates[0])]

    def append_point(time, rate):
        time = float(
            np.clip(
                time,
                Tstart,
                Tstop,
            )
        )

        rate = float(rate)

        # Come nella funzione funzionante: non si torna
        # indietro nel tempo.
        if time < curve_times[-1] - tolerance:
            return

        same_time = np.isclose(
            time,
            curve_times[-1],
            atol=tolerance,
            rtol=0.0,
        )

        same_rate = np.isclose(
            rate,
            curve_rates[-1],
            atol=tolerance,
            rtol=0.0,
        )

        if same_time:
            if not same_rate:
                curve_rates[-1] = rate

            return

        curve_times.append(time)
        curve_rates.append(rate)

    for transition in transitions:
        start_time = transition["start_time"]
        start_rate = transition["start_rate"]

        end_time = transition["end_time"]
        end_rate = transition["end_rate"]

        direction = transition["direction"]

        if direction == "constant":
            if start_time > curve_times[-1] + tolerance:
                append_point(
                    start_time,
                    curve_rates[-1],
                )

            continue

        current_time = curve_times[-1]

        if start_time > current_time + tolerance:
            append_point(
                start_time,
                curve_rates[-1],
            )

        effective_start_time = max(
            start_time,
            curve_times[-1],
        )

        if end_time <= effective_start_time + tolerance:
            continue

        append_point(
            effective_start_time,
            curve_rates[-1],
        )

        append_point(
            end_time,
            end_rate,
        )

    # -------------------------------------------------
    # ESTENSIONE FINO A TSTOP
    # -------------------------------------------------
    if curve_times[-1] < Tstop - tolerance:
        append_point(
            Tstop,
            float(rates[-1]),
        )

    else:
        curve_times[-1] = Tstop
        curve_rates[-1] = float(rates[-1])

    curve_times = np.asarray(
        curve_times,
        dtype=float,
    )

    curve_rates = np.asarray(
        curve_rates,
        dtype=float,
    )

    curve_times[0] = Tstart
    curve_times[-1] = Tstop

    # -------------------------------------------------
    # CONTROLLO DEI PRIMI DUE E ULTIMI DUE RATE
    # -------------------------------------------------
    T_90_start = float(T_90_start)
    T_90_stop = float(T_90_stop)

    if (
        not np.isfinite(T_90_start)
        or not np.isfinite(T_90_stop)
    ):
        raise ValueError(
            "T_90_start and T_90_stop must be finite"
        )

    if T_90_stop <= T_90_start:
        raise ValueError(
            "T_90_stop must be greater than T_90_start"
        )

    t90_left = max(Tstart, T_90_start)
    t90_right = min(Tstop, T_90_stop)

    if t90_right <= t90_left + tolerance:
        raise ValueError(
            "The T90 interval does not overlap the light curve"
        )

    # Media temporale della curva nel T90.
    internal_mask = (
        (curve_times > t90_left)
        & (curve_times < t90_right)
    )

    t90_times = np.concatenate(
        (
            np.array([t90_left], dtype=float),
            curve_times[internal_mask],
            np.array([t90_right], dtype=float),
        )
    )

    t90_rates = np.interp(
        t90_times,
        curve_times,
        curve_rates,
    )

    mean_rate_t90 = float(
        np.trapz(t90_rates, t90_times)
        / (t90_right - t90_left)
    )

    minimum_rate = float(np.min(curve_rates))

    left_indices = np.arange(
        min(2, curve_rates.size),
        dtype=int,
    )

    right_indices = np.arange(
        max(0, curve_rates.size - 2),
        curve_rates.size,
        dtype=int,
    )

    left_is_high = bool(
        np.any(curve_rates[left_indices] >= mean_rate_t90)
    )

    right_is_high = bool(
        np.any(curve_rates[right_indices] >= mean_rate_t90)
    )

    if left_is_high and right_is_high:
        # Entrambe le code sono troppo alte:
        # porta tutti e quattro i punti al minimo globale.
        edge_indices = np.unique(
            np.concatenate(
                (left_indices, right_indices)
            )
        )
        curve_rates[edge_indices] = minimum_rate

    elif left_is_high:
        # Solo la coda sinistra è troppo alta:
        # usa il valore più basso della coda destra.
        right_low_rate = float(
            np.min(curve_rates[right_indices])
        )
        curve_rates[left_indices] = right_low_rate

    elif right_is_high:
        # Solo la coda destra è troppo alta:
        # usa il valore più basso della coda sinistra.
        left_low_rate = float(
            np.min(curve_rates[left_indices])
        )
        curve_rates[right_indices] = left_low_rate
    if curve_rates.size >= 5:
        left_reference_rate = float(curve_rates[2])
        right_reference_rate = float(curve_rates[-3])

        # I primi due rate non devono superare il terzo.
        if np.any(curve_rates[:2] > left_reference_rate):
            curve_rates[:2] = left_reference_rate

        # Gli ultimi due rate non devono superare
        # il punto immediatamente precedente.
        if np.any(curve_rates[-2:] > right_reference_rate):
            curve_rates[-2:] = right_reference_rate

    if not np.isclose(curve_times[0], Tstart, atol=tolerance, rtol=0.0):
        raise RuntimeError("The light curve does not start at Tstart")

    if not np.isclose(curve_times[-1], Tstop, atol=tolerance, rtol=0.0):
        raise RuntimeError("The light curve does not end at Tstop")
    
    return curve_rates, curve_times
