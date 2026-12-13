use crate::UnitError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DimVec(pub [i8; 7]);

impl DimVec {
    pub const DIMENSIONLESS: DimVec = DimVec([0; 7]);
    pub const MASS: DimVec = DimVec([1, 0, 0, 0, 0, 0, 0]);
    pub const LENGTH: DimVec = DimVec([0, 1, 0, 0, 0, 0, 0]);
    pub const AREA: DimVec = DimVec([0, 2, 0, 0, 0, 0, 0]);
    pub const VOLUME: DimVec = DimVec([0, 3, 0, 0, 0, 0, 0]);
    pub const TIME: DimVec = DimVec([0, 0, 1, 0, 0, 0, 0]);
    pub const TEMP: DimVec = DimVec([0, 0, 0, 0, 1, 0, 0]);
    pub const CURRENT: DimVec = DimVec([0, 0, 0, 1, 0, 0, 0]);
    pub const AMOUNT: DimVec = DimVec([0, 0, 0, 0, 0, 1, 0]);
    pub const LUMINOUS: DimVec = DimVec([0, 0, 0, 0, 0, 0, 1]);
    pub const FREQUENCY: DimVec = DimVec([0, 0, -1, 0, 0, 0, 0]);
    pub const SPEED: DimVec = DimVec([0, 1, -1, 0, 0, 0, 0]);
    pub const PRESSURE: DimVec = DimVec([1, -1, -2, 0, 0, 0, 0]);
    pub const ENERGY: DimVec = DimVec([1, 2, -2, 0, 0, 0, 0]);
    pub const POWER: DimVec = DimVec([1, 2, -3, 0, 0, 0, 0]);
    pub const RESISTANCE: DimVec = DimVec([1, 2, -3, -2, 0, 0, 0]);
    pub const VOLTAGE: DimVec = DimVec([1, 2, -3, -1, 0, 0, 0]);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnitDef {
    pub id: u16,
    pub canonical: &'static str,
    pub dim: DimVec,
    pub scale_num: i128,
    pub scale_den: u128,
    pub offset_num: i128,
    pub offset_den: u128,
}

impl UnitDef {
    #[inline]
    pub const fn is_affine(self) -> bool {
        self.offset_num != 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RationalQty {
    pub num: i128,
    pub den: u128,
    pub dim: DimVec,
}

impl RationalQty {
    pub fn new(num: i128, den: u128, dim: DimVec) -> Result<Self, UnitError> {
        if den == 0 {
            return Err(UnitError::DivisionByZero);
        }
        if num == 0 {
            return Ok(Self { num: 0, den: 1, dim });
        }
        let g = gcd_u128(num.unsigned_abs(), den);
        Ok(Self {
            num: num / (g as i128),
            den: den / g,
            dim,
        })
    }

    pub fn checked_sub(self, other: Self) -> Result<Self, UnitError> {
        if self.dim != other.dim {
            return Err(UnitError::DimensionMismatch);
        }
        let g = gcd_u128(self.den, other.den);
        let d1 = self.den / g;
        let d2 = other.den / g;
        let lcm_den = d1.checked_mul(other.den).ok_or(UnitError::Overflow)?;
        let lhs = self
            .num
            .checked_mul(d2 as i128)
            .ok_or(UnitError::Overflow)?;
        let rhs = other
            .num
            .checked_mul(d1 as i128)
            .ok_or(UnitError::Overflow)?;
        let diff = lhs.checked_sub(rhs).ok_or(UnitError::Overflow)?;
        Self::new(diff, lcm_den, self.dim)
    }

    pub fn abs(self) -> Result<Self, UnitError> {
        let n = self.num.checked_abs().ok_or(UnitError::Overflow)?;
        Ok(Self {
            num: n,
            den: self.den,
            dim: self.dim,
        })
    }

    /// Exact comparison `self <= other` using cross-multiplication in u128/i128 (without overflow).
    pub fn le_same_dim(self, other: Self) -> Result<bool, UnitError> {
        if self.dim != other.dim {
            return Err(UnitError::DimensionMismatch);
        }
        // Compare num1 / den1 <= num2 / den2
        match (self.num < 0, other.num < 0) {
            (true, false) => Ok(true),
            (false, true) => Ok(false),
            (false, false) => Ok(cmp_u128_frac(
                self.num as u128,
                self.den,
                other.num as u128,
                other.den,
            ) != core::cmp::Ordering::Greater),
            (true, true) => Ok(cmp_u128_frac(
                self.num.unsigned_abs(),
                self.den,
                other.num.unsigned_abs(),
                other.den,
            ) != core::cmp::Ordering::Less),
        }
    }

    pub fn mul_scalar_ratio(self, r_num: u128, r_den: u128) -> Result<Self, UnitError> {
        if r_den == 0 {
            return Err(UnitError::DivisionByZero);
        }
        let g1 = gcd_u128(self.num.unsigned_abs(), r_den);
        let g2 = gcd_u128(r_num, self.den);
        let n_abs = (self.num.unsigned_abs() / g1)
            .checked_mul(r_num / g2)
            .ok_or(UnitError::Overflow)?;
        let d = (self.den / g2)
            .checked_mul(r_den / g1)
            .ok_or(UnitError::Overflow)?;
        let n_i128 = i128::try_from(n_abs).map_err(|_| UnitError::Overflow)?;
        let signed_n = if self.num < 0 { -n_i128 } else { n_i128 };
        Self::new(signed_n, d, self.dim)
    }
}

#[inline]
pub const fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    if a == 0 { 1 } else { a }
}

/// Exact comparison of `a_num / a_den` vs `b_num / b_den` via 256-bit schoolbook product.
fn cmp_u128_frac(a_num: u128, a_den: u128, b_num: u128, b_den: u128) -> core::cmp::Ordering {
    let lhs = mul_u128_wide(a_num, b_den);
    let rhs = mul_u128_wide(b_num, a_den);
    lhs.cmp(&rhs)
}

#[inline]
fn mul_u128_wide(a: u128, b: u128) -> (u128, u128) {
    let a_lo = a as u64 as u128;
    let a_hi = a >> 64;
    let b_lo = b as u64 as u128;
    let b_hi = b >> 64;

    let p0 = a_lo * b_lo;
    let p1 = a_lo * b_hi;
    let p2 = a_hi * b_lo;
    let p3 = a_hi * b_hi;

    let mid = (p0 >> 64) + (p1 as u64 as u128) + (p2 as u64 as u128);
    let lo = (p0 as u64 as u128) | ((mid & 0xFFFF_FFFF_FFFF_FFFF) << 64);
    let hi = p3 + (p1 >> 64) + (p2 >> 64) + (mid >> 64);
    (hi, lo)
}

const fn udef(
    id: u16,
    canonical: &'static str,
    dim: DimVec,
    scale_num: i128,
    scale_den: u128,
) -> UnitDef {
    UnitDef {
        id,
        canonical,
        dim,
        scale_num,
        scale_den,
        offset_num: 0,
        offset_den: 1,
    }
}

pub const UNIT_REGISTRY: &[UnitDef] = &[
    udef(0, "", DimVec::DIMENSIONLESS, 1, 1),
    // Mass (1..=9)
    udef(1, "kg", DimVec::MASS, 1, 1),
    udef(2, "g", DimVec::MASS, 1, 1_000),
    udef(3, "tonne", DimVec::MASS, 1_000, 1),
    udef(4, "ton", DimVec::MASS, 90_718_474, 100_000),
    udef(5, "long_ton", DimVec::MASS, 10_160_469_088, 10_000_000),
    udef(6, "lb", DimVec::MASS, 45_359_237, 100_000_000),
    udef(7, "oz", DimVec::MASS, 45_359_237, 1_600_000_000),
    udef(8, "mg", DimVec::MASS, 1, 1_000_000),
    udef(9, "ug", DimVec::MASS, 1, 1_000_000_000),
    // Length (10..=22)
    udef(10, "m", DimVec::LENGTH, 1, 1),
    udef(11, "km", DimVec::LENGTH, 1_000, 1),
    udef(12, "cm", DimVec::LENGTH, 1, 100),
    udef(13, "mm", DimVec::LENGTH, 1, 1_000),
    udef(14, "mi", DimVec::LENGTH, 1_609_344, 1_000),
    udef(15, "ft", DimVec::LENGTH, 3_048, 10_000),
    udef(16, "yd", DimVec::LENGTH, 9_144, 10_000),
    udef(17, "in", DimVec::LENGTH, 254, 10_000),
    udef(18, "nmi", DimVec::LENGTH, 1_852, 1),
    udef(19, "AU", DimVec::LENGTH, 149_597_870_700, 1),
    udef(20, "ly", DimVec::LENGTH, 9_460_730_472_580_800, 1),
    udef(21, "pc", DimVec::LENGTH, 30_856_775_814_913_673, 1),
    udef(22, "um", DimVec::LENGTH, 1, 1_000_000),
    // Area (25..=29, 68)
    udef(25, "m^2", DimVec::AREA, 1, 1),
    udef(26, "km^2", DimVec::AREA, 1_000_000, 1),
    udef(27, "ha", DimVec::AREA, 10_000, 1),
    udef(28, "acre", DimVec::AREA, 40_468_564_224, 10_000_000),
    udef(29, "cm^2", DimVec::AREA, 1, 10_000),
    udef(68, "mm^2", DimVec::AREA, 1, 1_000_000),
    // Volume (30..=35, 69)
    udef(30, "m^3", DimVec::VOLUME, 1, 1),
    udef(31, "L", DimVec::VOLUME, 1, 1_000),
    udef(32, "mL", DimVec::VOLUME, 1, 1_000_000),
    udef(33, "gal", DimVec::VOLUME, 3_785_411_784, 1_000_000_000_000),
    udef(34, "imp_gal", DimVec::VOLUME, 454_609, 100_000_000),
    udef(35, "cm^3", DimVec::VOLUME, 1, 1_000_000),
    udef(69, "mm^3", DimVec::VOLUME, 1, 1_000_000_000),
    // Time (39..=44)
    udef(39, "ms", DimVec::TIME, 1, 1_000),
    udef(40, "s", DimVec::TIME, 1, 1),
    udef(41, "min", DimVec::TIME, 60, 1),
    udef(42, "hour", DimVec::TIME, 3_600, 1),
    udef(43, "day", DimVec::TIME, 86_400, 1),
    udef(44, "year", DimVec::TIME, 31_557_600, 1),
    // Speed (45..=48)
    udef(45, "m/s", DimVec::SPEED, 1, 1),
    udef(46, "km/h", DimVec::SPEED, 10, 36),
    udef(47, "mph", DimVec::SPEED, 1_609_344, 3_600_000),
    udef(48, "knots", DimVec::SPEED, 1_852, 3_600),
    // Pressure (50..=54)
    udef(50, "Pa", DimVec::PRESSURE, 1, 1),
    udef(51, "kPa", DimVec::PRESSURE, 1_000, 1),
    udef(52, "bar", DimVec::PRESSURE, 100_000, 1),
    udef(53, "atm", DimVec::PRESSURE, 101_325, 1),
    udef(54, "psi", DimVec::PRESSURE, 689_475_729_316_836, 100_000_000_000),
    // Energy (55..=59, 66)
    udef(55, "J", DimVec::ENERGY, 1, 1),
    udef(56, "kJ", DimVec::ENERGY, 1_000, 1),
    udef(57, "kWh", DimVec::ENERGY, 3_600_000, 1),
    udef(58, "cal", DimVec::ENERGY, 4_184, 1_000),
    udef(59, "kcal", DimVec::ENERGY, 4_184, 1),
    udef(66, "MJ", DimVec::ENERGY, 1_000_000, 1),
    // Power (60..=62, 67)
    udef(60, "W", DimVec::POWER, 1, 1),
    udef(61, "kW", DimVec::POWER, 1_000, 1),
    udef(62, "MW", DimVec::POWER, 1_000_000, 1),
    udef(67, "hp", DimVec::POWER, 74_569_987_158_227_022, 100_000_000_000_000),
    // Temperature (63..=65)
    udef(63, "K", DimVec::TEMP, 1, 1),
    UnitDef {
        id: 64,
        canonical: "degC",
        dim: DimVec::TEMP,
        scale_num: 1,
        scale_den: 1,
        offset_num: 27_315,
        offset_den: 100,
    },
    UnitDef {
        id: 65,
        canonical: "degF",
        dim: DimVec::TEMP,
        scale_num: 5,
        scale_den: 9,
        offset_num: 45_967,
        offset_den: 180,
    },
    // Electrical Resistance (70..=73)
    udef(70, "Ω", DimVec::RESISTANCE, 1, 1),
    udef(71, "kΩ", DimVec::RESISTANCE, 1_000, 1),
    udef(72, "MΩ", DimVec::RESISTANCE, 1_000_000, 1),
    udef(73, "mΩ", DimVec::RESISTANCE, 1, 1_000),
    // Electric Current (74..=77)
    udef(74, "A", DimVec::CURRENT, 1, 1),
    udef(75, "mA", DimVec::CURRENT, 1, 1_000),
    udef(76, "uA", DimVec::CURRENT, 1, 1_000_000),
    udef(77, "kA", DimVec::CURRENT, 1_000, 1),
    // Amount of substance (78..=79)
    udef(78, "mol", DimVec::AMOUNT, 1, 1),
    udef(79, "mmol", DimVec::AMOUNT, 1, 1_000),
    // Luminous intensity (80)
    udef(80, "cd", DimVec::LUMINOUS, 1, 1),
    // Frequency (81..=84)
    udef(81, "Hz", DimVec::FREQUENCY, 1, 1),
    udef(82, "kHz", DimVec::FREQUENCY, 1_000, 1),
    udef(83, "MHz", DimVec::FREQUENCY, 1_000_000, 1),
    udef(84, "GHz", DimVec::FREQUENCY, 1_000_000_000, 1),
    // Voltage (85..=87)
    udef(85, "V", DimVec::VOLTAGE, 1, 1),
    udef(86, "mV", DimVec::VOLTAGE, 1, 1_000),
    udef(87, "kV", DimVec::VOLTAGE, 1_000, 1),
];

pub fn unit_by_id(id: u16) -> Option<UnitDef> {
    UNIT_REGISTRY.iter().copied().find(|u| u.id == id)
}

pub fn parse_unit(sym: &str) -> Result<UnitDef, UnitError> {
    let s = sym.trim();
    if s.is_empty() {
        return Ok(UNIT_REGISTRY[0]);
    }
    let id = match s {
        "kg" => 1,
        "g" => 2,
        "tonne" | "t" | "metric_ton" => 3,
        "ton" | "short_ton" => 4,
        "long_ton" | "imp_ton" => 5,
        "lb" | "lbs" => 6,
        "oz" => 7,
        "mg" => 8,
        "ug" | "µg" | "μg" => 9,
        "m" => 10,
        "km" => 11,
        "cm" => 12,
        "mm" => 13,
        "mi" => 14,
        "ft" => 15,
        "yd" => 16,
        "in" => 17,
        "nmi" => 18,
        "AU" | "au" => 19,
        "ly" => 20,
        "pc" => 21,
        "um" | "µm" | "μm" => 22,
        "m^2" | "m2" | "m²" => 25,
        "km^2" | "km2" | "km²" => 26,
        "ha" => 27,
        "acre" | "acres" => 28,
        "cm^2" | "cm2" | "cm²" => 29,
        "mm^2" | "mm2" | "mm²" => 68,
        "m^3" | "m3" | "m³" => 30,
        "L" | "l" => 31,
        "mL" | "ml" => 32,
        "gal" | "us_gal" => 33,
        "imp_gal" | "uk_gal" => 34,
        "cm^3" | "cm3" | "cm³" | "cc" => 35,
        "mm^3" | "mm3" | "mm³" => 69,
        "ms" => 39,
        "s" | "sec" => 40,
        "min" => 41,
        "hour" | "hours" | "hr" | "h" => 42,
        "day" | "days" | "d" => 43,
        "year" | "years" | "yr" => 44,
        "m/s" => 45,
        "km/h" | "kph" => 46,
        "mph" => 47,
        "knots" | "knot" | "kn" => 48,
        "Pa" | "pa" => 50,
        "kPa" | "kpa" => 51,
        "bar" => 52,
        "atm" => 53,
        "psi" => 54,
        "J" => 55,
        "kJ" | "kj" => 56,
        "kWh" | "kwh" => 57,
        "cal" => 58,
        "kcal" => 59,
        "MJ" => 66,
        "W" => 60,
        "kW" | "kw" => 61,
        "MW" => 62,
        "hp" => 67,
        "K" | "kelvin" => 63,
        "°C" | "C" | "degC" | "degc" | "celsius" => 64,
        "°F" | "F" | "degF" | "degf" | "fahrenheit" => 65,
        "Ω" | "Ω" | "ohm" | "ohms" | "Ohm" | "Ohms" => 70,
        "kΩ" | "kΩ" | "kohm" | "kOhm" | "kohms" | "kOhms" => 71,
        "MΩ" | "MΩ" | "Mohm" | "MOhm" | "Mohms" | "MOhms" => 72,
        "mΩ" | "mΩ" | "mohm" | "mohms" => 73,
        "A" | "amp" | "amps" | "ampere" | "amperes" => 74,
        "mA" => 75,
        "uA" | "µA" | "μA" => 76,
        "kA" => 77,
        "mol" | "mole" | "moles" => 78,
        "mmol" => 79,
        "cd" | "candela" => 80,
        "Hz" | "hz" => 81,
        "kHz" | "khz" => 82,
        "MHz" | "mhz" => 83,
        "GHz" | "ghz" => 84,
        "V" | "volt" | "volts" => 85,
        "mV" => 86,
        "kV" => 87,
        _ => return Err(UnitError::UnknownUnit),
    };
    unit_by_id(id).ok_or(UnitError::UnknownUnit)
}

/// Parses an integer, decimal, or `a/b` rational string (stripping thousands commas).
pub fn parse_decimal_rational(input: &str) -> Result<(i128, u128), UnitError> {
    let s = input.trim();
    if s.is_empty() {
        return Err(UnitError::InvalidNumber);
    }

    if let Some((num_s, den_s)) = s.split_once('/') {
        let (n1, d1) = parse_decimal_no_slash(num_s.trim())?;
        let (n2, d2) = parse_decimal_no_slash(den_s.trim())?;
        if n2 == 0 {
            return Err(UnitError::DivisionByZero);
        }
        let sign = if (n1 < 0) ^ (n2 < 0) { -1i128 } else { 1i128 };
        let num = n1
            .unsigned_abs()
            .checked_mul(d2)
            .ok_or(UnitError::Overflow)?;
        let den = d1
            .checked_mul(n2.unsigned_abs())
            .ok_or(UnitError::Overflow)?;
        let g = gcd_u128(num, den);
        let num_i = i128::try_from(num / g).map_err(|_| UnitError::Overflow)?;
        return Ok((sign * num_i, den / g));
    }

    parse_decimal_no_slash(s)
}

fn parse_decimal_no_slash(s: &str) -> Result<(i128, u128), UnitError> {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return Err(UnitError::InvalidNumber);
    }
    let mut i = 0usize;
    let mut neg = false;
    if bytes[i] == b'-' {
        neg = true;
        i += 1;
    } else if bytes[i] == b'+' {
        i += 1;
    }
    if i >= bytes.len() {
        return Err(UnitError::InvalidNumber);
    }

    // Split optional exponent (`e` or `E`)
    let (mant_str, exp10): (&str, i32) = if let Some(epos) = bytes[i..]
        .iter()
        .position(|&b| b == b'e' || b == b'E')
    {
        let abs_pos = i + epos;
        let exp_part = &s[abs_pos + 1..];
        if exp_part.is_empty()
            || !exp_part
                .bytes()
                .all(|b| b.is_ascii_digit() || b == b'-' || b == b'+')
        {
            return Err(UnitError::InvalidNumber);
        }
        let exp_val = exp_part
            .parse::<i32>()
            .map_err(|_| UnitError::InvalidNumber)?;
        if !(-30..=30).contains(&exp_val) {
            return Err(UnitError::Overflow);
        }
        (&s[i..abs_pos], exp_val)
    } else {
        (&s[i..], 0)
    };

    if mant_str.is_empty() {
        return Err(UnitError::InvalidNumber);
    }

    let (int_part, frac_part) = match mant_str.split_once('.') {
        Some((ip, fp)) => {
            if fp.contains('.') || fp.contains(',') {
                return Err(UnitError::InvalidNumber);
            }
            (ip, Some(fp))
        }
        None => (mant_str, None),
    };

    // Validate thousands commas in int_part if present
    if int_part.contains(',') {
        let mut groups = int_part.split(',');
        let first = groups.next().unwrap_or("");
        if first.is_empty() || first.len() > 3 || !first.bytes().all(|b| b.is_ascii_digit()) {
            return Err(UnitError::InvalidNumber);
        }
        for grp in groups {
            if grp.len() != 3 || !grp.bytes().all(|b| b.is_ascii_digit()) {
                return Err(UnitError::InvalidNumber);
            }
        }
    }

    let mut mantissa: u128 = 0;
    let mut frac_digits: u32 = 0;
    let mut any_digit = false;

    for b in int_part.bytes() {
        if b == b',' {
            continue;
        }
        if !b.is_ascii_digit() {
            return Err(UnitError::InvalidNumber);
        }
        any_digit = true;
        mantissa = mantissa
            .checked_mul(10)
            .and_then(|v| v.checked_add((b - b'0') as u128))
            .ok_or(UnitError::Overflow)?;
    }
    if let Some(fp) = frac_part {
        for b in fp.bytes() {
            if !b.is_ascii_digit() {
                return Err(UnitError::InvalidNumber);
            }
            any_digit = true;
            mantissa = mantissa
                .checked_mul(10)
                .and_then(|v| v.checked_add((b - b'0') as u128))
                .ok_or(UnitError::Overflow)?;
            frac_digits += 1;
        }
    }

    if !any_digit {
        return Err(UnitError::InvalidNumber);
    }

    let net_exp = exp10 - (frac_digits as i32);
    let (num_scaled, den_scaled) = if net_exp >= 0 {
        let pow = 10u128
            .checked_pow(net_exp as u32)
            .ok_or(UnitError::Overflow)?;
        let n = mantissa.checked_mul(pow).ok_or(UnitError::Overflow)?;
        (n, 1u128)
    } else {
        let den = 10u128
            .checked_pow((-net_exp) as u32)
            .ok_or(UnitError::Overflow)?;
        (mantissa, den)
    };

    let g = gcd_u128(num_scaled, den_scaled);
    let num_u = num_scaled / g;
    let den_u = den_scaled / g;
    let num_i = i128::try_from(num_u).map_err(|_| UnitError::Overflow)?;
    Ok((if neg { -num_i } else { num_i }, den_u))
}

/// Converts a value in `unit` to SI scale ONLY (ignoring affine offsets such as `degC`/`degF` +273.15 K).
/// Used for unit tolerances and deltas (`1 degC` diff == `1 K` diff; `1 degF` diff == `5/9 K` diff).
pub fn scale_only_to_si_rational(num: i128, den: u128, unit: UnitDef) -> Result<RationalQty, UnitError> {
    if den == 0 {
        return Err(UnitError::DivisionByZero);
    }
    RationalQty::new(num, den, unit.dim)?
        .mul_scalar_ratio(unit.scale_num.unsigned_abs(), unit.scale_den)
}

pub fn to_si_rational(num: i128, den: u128, unit: UnitDef) -> Result<RationalQty, UnitError> {
    if den == 0 {
        return Err(UnitError::DivisionByZero);
    }
    if unit.is_affine() {
        // SI Kelvin = (val + offset) * scale (note: for degF, T_K = (T_F + 459.67) * 5/9
        // with offset = 45967/180? Check: 45967/100 * 5/9 = 229835/900 = 45967/180!
        // In spec table §2.6: `offset_num = 45967, offset_den = 180` ALREADY equals 459.67 * 5/9,
        // so T_K = val * (scale_num/scale_den) + (offset_num/offset_den)!)
        // Verify: 32 * 5/9 + 45967/180 = (3200 + 45967)/180 = 49167/180 = 273.15 K exact!
        // And for degC: 0 * 1/1 + 27315/100 = 273.15 K exact!
        let scaled = RationalQty::new(num, den, unit.dim)?
            .mul_scalar_ratio(unit.scale_num.unsigned_abs(), unit.scale_den)?;
        let offset = RationalQty::new(unit.offset_num, unit.offset_den, unit.dim)?;
        let g = gcd_u128(scaled.den, offset.den);
        let d1 = scaled.den / g;
        let d2 = offset.den / g;
        let lcm = d1.checked_mul(offset.den).ok_or(UnitError::Overflow)?;
        let lhs = scaled
            .num
            .checked_mul(d2 as i128)
            .ok_or(UnitError::Overflow)?;
        let rhs = offset
            .num
            .checked_mul(d1 as i128)
            .ok_or(UnitError::Overflow)?;
        let sum = lhs.checked_add(rhs).ok_or(UnitError::Overflow)?;
        return RationalQty::new(sum, lcm, unit.dim);
    }

    RationalQty::new(num, den, unit.dim)?
        .mul_scalar_ratio(unit.scale_num.unsigned_abs(), unit.scale_den)
}
