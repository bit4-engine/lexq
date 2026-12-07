use crate::DateError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct CivilDate {
    pub year: i32,
    pub month: u8,
    pub day: u8,
}

impl CivilDate {
    pub fn new(year: i32, month: u8, day: u8) -> Result<Self, DateError> {
        let astro = hist_to_astro(year)?;
        if !(1..=12).contains(&month) {
            return Err(DateError::InvalidMonth);
        }
        let max_day = days_in_month_astro(astro, month);
        if !(1..=max_day).contains(&day) {
            return Err(DateError::InvalidDay);
        }
        Ok(Self { year, month, day })
    }
}

#[inline]
pub const fn hist_to_astro(hist_year: i32) -> Result<i64, DateError> {
    if hist_year == 0 {
        return Err(DateError::ZeroYearForbidden);
    }
    if hist_year < -100_000_000 || hist_year > 100_000_000 {
        return Err(DateError::OutOfRangeYear);
    }
    if hist_year < 0 {
        Ok((hist_year as i64) + 1)
    } else {
        Ok(hist_year as i64)
    }
}

#[inline]
pub const fn is_leap_astro(astro_year: i64) -> bool {
    (astro_year % 4 == 0 && astro_year % 100 != 0) || (astro_year % 400 == 0)
}

#[inline]
pub const fn days_in_month_astro(astro_year: i64, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_astro(astro_year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Howard Hinnant's proleptic Gregorian civil-day count from Unix epoch (1970-01-01 = 0),
/// using historical years (`-1` = 1 BCE -> astro `0`, `+1` = 1 CE -> astro `1`).
pub fn days_from_civil(hist_year: i32, month: u8, day: u8) -> Result<i64, DateError> {
    let astro = hist_to_astro(hist_year)?;
    if !(1..=12).contains(&month) {
        return Err(DateError::InvalidMonth);
    }
    let max_day = days_in_month_astro(astro, month);
    if !(1..=max_day).contains(&day) {
        return Err(DateError::InvalidDay);
    }
    let m = month as i64;
    let d = day as i64;
    let y = astro - if m <= 2 { 1 } else { 0 };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Ok(era * 146_097 + doe - 719_468)
}

pub fn completed_years(
    start: (i32, u8, u8),
    end: (i32, u8, u8),
) -> Result<i64, DateError> {
    let a1 = hist_to_astro(start.0)?;
    let a2 = hist_to_astro(end.0)?;
    // Validate dates
    let _ = days_from_civil(start.0, start.1, start.2)?;
    let _ = days_from_civil(end.0, end.1, end.2)?;
    let adj = if (end.1, end.2) < (start.1, start.2) { 1 } else { 0 };
    Ok(a2 - a1 - adj)
}
