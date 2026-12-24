use thiserror::Error;

#[derive(Debug, Error)]
pub enum LutError {
    #[error("missing LUT_3D_SIZE header in .cube file")]
    MissingSize,
    #[error("unsupported LUT_3D_SIZE {0} (must be between 2 and 65)")]
    InvalidSize(usize),
    #[error("invalid RGB triple at line {line}")]
    InvalidEntry { line: usize },
    #[error("expected {expected} LUT entries, found {actual}")]
    EntryCountMismatch { expected: usize, actual: usize },
}

/// A 3D color-grading LUT parsed from standard Adobe `.cube` format (e.g. 33x33x33).
#[derive(Clone, Debug, PartialEq)]
pub struct Lut3d {
    pub title: String,
    pub size: usize,
    /// Flattened `[r_idx + size * (g_idx + size * b_idx)]` RGB triples in `0.0..=1.0`.
    pub data: Vec<[f32; 3]>,
}

impl Lut3d {
    /// Creates an identity `size x size x size` 3D LUT.
    pub fn identity(size: usize) -> Self {
        let mut data = Vec::with_capacity(size * size * size);
        let denom = (size.saturating_sub(1)).max(1) as f32;
        for b in 0..size {
            for g in 0..size {
                for r in 0..size {
                    data.push([r as f32 / denom, g as f32 / denom, b as f32 / denom]);
                }
            }
        }
        Self {
            title: "Identity".into(),
            size,
            data,
        }
    }

    /// Parses standard Adobe `.cube` 3D LUT text.
    pub fn from_cube_str(text: &str) -> Result<Self, LutError> {
        let mut title = String::new();
        let mut size: Option<usize> = None;
        let mut data = Vec::new();

        for (idx, raw_line) in text.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(rest) = line.strip_prefix("TITLE") {
                title = rest.trim().trim_matches('"').to_string();
                continue;
            }
            if let Some(rest) = line.strip_prefix("LUT_3D_SIZE") {
                let parsed: usize = rest
                    .trim()
                    .parse()
                    .map_err(|_| LutError::InvalidSize(0))?;
                if !(2..=65).contains(&parsed) {
                    return Err(LutError::InvalidSize(parsed));
                }
                size = Some(parsed);
                continue;
            }
            if line.starts_with("DOMAIN_MIN") || line.starts_with("DOMAIN_MAX") {
                continue;
            }
            let mut parts = line.split_whitespace();
            let parse_f = |opt: Option<&str>| -> Result<f32, LutError> {
                opt.ok_or(LutError::InvalidEntry { line: idx + 1 })?
                    .parse::<f32>()
                    .map_err(|_| LutError::InvalidEntry { line: idx + 1 })
            };
            let r = parse_f(parts.next())?;
            let g = parse_f(parts.next())?;
            let b = parse_f(parts.next())?;
            if parts.next().is_some() {
                return Err(LutError::InvalidEntry { line: idx + 1 });
            }
            data.push([r, g, b]);
        }

        let size = size.ok_or(LutError::MissingSize)?;
        let expected = size * size * size;
        if data.len() != expected {
            return Err(LutError::EntryCountMismatch {
                expected,
                actual: data.len(),
            });
        }
        Ok(Self { title, size, data })
    }

    /// Trilinearly samples an RGB color in `[0.0, 1.0]^3`.
    pub fn sample(&self, rgb: [f32; 3]) -> [f32; 3] {
        let max_idx = (self.size - 1) as f32;
        let rx = rgb[0].clamp(0.0, 1.0) * max_idx;
        let gx = rgb[1].clamp(0.0, 1.0) * max_idx;
        let bx = rgb[2].clamp(0.0, 1.0) * max_idx;

        let r0 = (rx.floor() as usize).min(self.size - 1);
        let g0 = (gx.floor() as usize).min(self.size - 1);
        let b0 = (bx.floor() as usize).min(self.size - 1);
        let r1 = (r0 + 1).min(self.size - 1);
        let g1 = (g0 + 1).min(self.size - 1);
        let b1 = (b0 + 1).min(self.size - 1);

        let fr = rx - r0 as f32;
        let fg = gx - g0 as f32;
        let fb = bx - b0 as f32;

        let at = |r: usize, g: usize, b: usize| self.data[r + self.size * (g + self.size * b)];
        let lerp3 = |a: [f32; 3], b: [f32; 3], t: f32| {
            [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            ]
        };

        let c00 = lerp3(at(r0, g0, b0), at(r1, g0, b0), fr);
        let c10 = lerp3(at(r0, g1, b0), at(r1, g1, b0), fr);
        let c01 = lerp3(at(r0, g0, b1), at(r1, g0, b1), fr);
        let c11 = lerp3(at(r0, g1, b1), at(r1, g1, b1), fr);
        let c0 = lerp3(c00, c10, fg);
        let c1 = lerp3(c01, c11, fg);
        lerp3(c0, c1, fb)
    }

    /// Exports RGBA32F texels for uploading to a Vulkan 3D texture.
    pub fn to_rgba32f(&self) -> Vec<[f32; 4]> {
        self.data
            .iter()
            .map(|&[r, g, b]| [r, g, b, 1.0])
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cube_and_trilinear_samples_identity() {
        let cube = "\
TITLE \"Test Warm\"
LUT_3D_SIZE 2
0.0 0.0 0.0
1.0 0.0 0.0
0.0 1.0 0.0
1.0 1.0 0.0
0.0 0.0 1.0
1.0 0.0 1.0
0.0 1.0 1.0
1.0 1.0 1.0
";
        let lut = Lut3d::from_cube_str(cube).unwrap();
        assert_eq!(lut.title, "Test Warm");
        assert_eq!(lut.size, 2);
        let s = lut.sample([0.25, 0.5, 0.75]);
        assert!((s[0] - 0.25).abs() < 1e-6);
        assert!((s[1] - 0.50).abs() < 1e-6);
        assert!((s[2] - 0.75).abs() < 1e-6);
    }

    #[test]
    fn rejects_truncated_cube() {
        let bad = "LUT_3D_SIZE 2\n0.0 0.0 0.0\n";
        assert!(matches!(
            Lut3d::from_cube_str(bad),
            Err(LutError::EntryCountMismatch {
                expected: 8,
                actual: 1
            })
        ));
    }
}
