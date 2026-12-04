"""Identity-point gate curvature of full plus uniform-phase intervention loss."""
import math


def intervention_coefficients(loop_count, beta):
    assert isinstance(loop_count, int) and loop_count >= 1
    assert math.isfinite(beta) and beta >= 0
    # A = ||sum_s g_s||^2, D = sum_s ||g_s - mean(g)||^2.
    # Full + beta * mean_phase(CF) has diagonal energy
    # A + beta/L * sum_s ||g_s||^2 = (1 + beta/L^2)*A + beta/L*D.
    return 1 + beta / loop_count**2, beta / loop_count


def objective_matched_terms(gradient, beta):
    from cycle_calibration import risk_terms
    coherent, dispersion = risk_terms(gradient)
    a, b = intervention_coefficients(gradient.shape[0], beta)
    return a * coherent, b * dispersion
