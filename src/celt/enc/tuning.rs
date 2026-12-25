//! The numbers behind the choices of the encoder, so that a search can look
//! for better ones.

macro_rules! tuning {
    ($($(#[$doc:meta])* $name:ident: $type:ty = $default:expr,)*) => {
        /// Constants of the encoder that affect quality but not the format.
        /// Made for `tools/tune.py`; no part of the stable interface.
        #[derive(Clone, Debug, PartialEq)]
        pub struct Tuning {
            $($(#[$doc])* pub $name: $type,)*
        }

        impl Default for Tuning {
            fn default() -> Self {
                Tuning { $($name: $default,)* }
            }
        }

        impl Tuning {
            /// Names and values of all constants.
            pub fn list(&self) -> Vec<(&'static str, f64)> {
                vec![$((stringify!($name), self.$name as f64),)*]
            }

            /// Changes a constant by name. Returns false if there is none.
            pub fn set(&mut self, name: &str, value: f64) -> bool {
                match name {
                    $(stringify!($name) => self.$name = value as $type,)*
                    _ => return false,
                }
                true
            }
        }
    };
}

tuning! {
    // Size of a frame with VBR.
    /// Activity below which a frame gets fewer bits.
    vbr_activity: f32 = 0.4,
    /// Largest share that joint stereo may save.
    vbr_stereo_max: f32 = 0.8,
    /// Joint stereo saving that changes nothing.
    vbr_stereo_offset: f32 = 0.1,
    /// Usual cost of the boosts, in 1/8 bit for 2.5 ms.
    vbr_boost_offset: f32 = 19.0,
    /// Effect of the strength of transients.
    vbr_transient_gain: f32 = 1.0,
    /// Strength of transients that changes nothing.
    vbr_transient_offset: f32 = 0.044,
    /// Effect of tonality, in bits for each bin.
    vbr_tonal_gain: f32 = 1.2,
    /// Tonality that counts as none.
    vbr_tonal_floor: f32 = 0.15,
    /// Tonality above the floor that changes nothing.
    vbr_tonal_offset: f32 = 0.12,
    /// Bits for each bin after a change of pitch.
    vbr_pitch_change: f32 = 0.8,
    /// Share of the changes kept with constrained VBR.
    vbr_constrained: f32 = 0.67,
    /// Effect of loudness against the recent average, at low bitrates.
    vbr_temporal: f32 = 0.0000031,

    // Boosts of single bands, in units of 6 dB.
    /// Fall of the masking curve towards higher bands.
    mask_up: f32 = 2.0,
    /// Fall of the masking curve towards lower bands.
    mask_down: f32 = 3.0,
    /// Range below the loudest band that matters.
    mask_range: f32 = 12.0,
    /// Steepest rise of the followed spectrum.
    boost_rise: f32 = 1.5,
    /// Steepest fall of the followed spectrum.
    boost_fall: f32 = 2.0,
    /// Distance kept to the median of nearby bands.
    boost_median: f32 = 1.0,
    /// Masking between channels.
    boost_cross: f32 = 4.0,
    /// Share of the boosts kept without unconstrained VBR.
    boost_constrained: f32 = 0.5,
    /// Gain below 1.6 kHz.
    boost_low: f32 = 2.0,
    /// Gain between the other two.
    boost_mid: f32 = 1.0,
    /// Gain above 3.2 kHz.
    boost_high: f32 = 0.5,
    /// Effect of leakage between bands.
    boost_leak: f32 = 1.0,
    /// Largest boost.
    boost_max: f32 = 4.0,

    // Tilt of the bit allocation. A higher one favours low bands.
    /// Tilt below 64 kb/s.
    trim_low_rate: f32 = 4.0,
    /// Tilt from 80 kb/s on.
    trim_high_rate: f32 = 5.0,
    /// Effect of correlation between channels.
    trim_stereo: f32 = 0.75,
    /// Slope of the spectrum that changes nothing.
    trim_slope_offset: f32 = 1.0,
    /// Slope of the spectrum for a step of the tilt.
    trim_slope: f32 = 6.0,
    /// Largest effect of the slope.
    trim_slope_max: f32 = 2.0,
    /// Effect of the strength of transients.
    trim_transient: f32 = 2.0,
    /// Effect of the slope of tonality.
    trim_tonal: f32 = 2.0,
    /// Slope of tonality that changes nothing.
    trim_tonal_offset: f32 = 0.05,

    // Time-frequency resolution.
    /// Preference for the resolution the transform has already.
    tf_bias: f32 = 0.04,
    /// Strength of transients without a preference.
    tf_center: f32 = 0.5,
    /// Least cost of a change between bands.
    tf_change: i32 = 80,

    /// Extra cost of a change at low bitrates, times the bytes of the frame.
    tf_change_low: i32 = 20480,

    // What to leave out or simplify at low bitrates.
    /// Factor for the rate that decides where intensity stereo begins.
    intensity_rate: f32 = 1.0,
    /// Advantage that separate channels need over mid and side.
    dual_stereo: f32 = 0.707107,
    /// Bits for 16 bins that keep a high band which was left out before.
    skip_start: f32 = 9.0,
    /// Likewise, if the band was coded before.
    skip_hold: f32 = 7.0,
    /// Added to the measure of peakiness. More means less spreading.
    spread_offset: i32 = 0,
    /// Share of the last frame's energy error that is made up for.
    energy_hold: f32 = 0.25,

    // Detection of transients.
    /// Metric that calls for short blocks.
    transient_threshold: i32 = 200,
    /// Decay of forward masking for each pair of samples.
    transient_forward: f32 = 0.0625,
    /// Decay of backward masking for each pair of samples.
    transient_backward: f32 = 0.125,
    /// Root of the metric that counts as no transient.
    transient_floor: f32 = 42.0,
    /// Average rise of the band energies that calls for short blocks.
    transient_jump: f32 = 1.0,
}
