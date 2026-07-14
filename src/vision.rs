//! OpenCV-backed template matching over screenshots.
//!
//! Semantic AT-SPI selectors remain the preferred targeting mechanism; this
//! module covers the rendering-only surfaces they cannot reach (canvas, games,
//! X clients without ATK, video) by locating a reference image on screen.
//! Matching runs on the raw full-resolution capture, so returned coordinates
//! are desktop coordinate pixels that `click`/`drag` accept directly.
//!
//! Uses normalized cross-correlation (`TM_CCOEFF_NORMED`): confidence is in
//! `0..=1` and threshold defaults are meaningful across screens. Multiple
//! matches are extracted greedily, suppressing a template-sized region around
//! each accepted peak so overlapping duplicates of the same hit are not
//! returned twice.
//!
//! Besides image templates, a template can be synthesized from a text string
//! (OpenCV Hershey font, several scales, both polarities) and matched the same
//! way. That is approximate by construction — Hershey glyphs differ from the
//! desktop's anti-aliased proportional fonts — so text matching uses a lower
//! default threshold and should be treated as a best-effort fallback when
//! AT-SPI text selectors cannot see the target.

use anyhow::{bail, Context, Result};
use opencv::core::{min_max_loc, no_array, Point, Rect, Scalar, Size, Vector};
use opencv::imgcodecs::{imdecode, IMREAD_COLOR, IMREAD_GRAYSCALE};
use opencv::imgproc;
use opencv::prelude::*;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Default minimum normalized correlation for an image-template match.
pub const DEFAULT_THRESHOLD: f64 = 0.8;
/// Default minimum normalized correlation for a synthesized-text match. Lower
/// than the image default because the Hershey render never matches the
/// desktop's font rendering exactly.
pub const DEFAULT_TEXT_THRESHOLD: f64 = 0.6;
/// Default cap on returned matches.
pub const DEFAULT_MAX_MATCHES: usize = 5;

/// Hershey font scales tried when synthesizing text templates, covering
/// roughly 10px to 30px of glyph height.
const TEXT_FONT_SCALES: &[f64] = &[0.5, 0.75, 1.0, 1.25];
const TEXT_FONT: i32 = imgproc::FONT_HERSHEY_SIMPLEX;
const TEXT_THICKNESS: i32 = 1;
const TEXT_MARGIN: i32 = 4;

#[derive(Debug, Clone, Copy)]
pub struct TemplateMatchOptions {
    /// Minimum normalized correlation (`0..=1`) to accept a match.
    pub threshold: f64,
    /// Maximum number of matches to return.
    pub max_matches: usize,
    /// Match in grayscale (default): faster and robust to minor color shifts.
    pub grayscale: bool,
}

impl Default for TemplateMatchOptions {
    fn default() -> Self {
        Self {
            threshold: DEFAULT_THRESHOLD,
            max_matches: DEFAULT_MAX_MATCHES,
            grayscale: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct TemplateMatch {
    /// Match centre, desktop coordinate pixels — pass directly to `click`.
    pub x: i32,
    /// Match centre, desktop coordinate pixels.
    pub y: i32,
    /// Normalized correlation score in `0..=1`.
    pub confidence: f64,
    /// Matched region (top-left origin), desktop coordinate pixels.
    pub bounds: TemplateMatchBounds,
    /// Hershey font scale of the synthesized text template that produced this
    /// match. Only present for text searches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub font_scale: Option<f64>,
    /// Whether the matching text template was light-on-dark. Only present for
    /// text searches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inverted: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct TemplateMatchBounds {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

/// Locate `template_image` inside `screen_image` (both encoded, e.g. PNG),
/// best match first.
pub fn find_template(
    screen_image: &[u8],
    template_image: &[u8],
    options: TemplateMatchOptions,
) -> Result<Vec<TemplateMatch>> {
    validate_threshold(options.threshold)?;
    let mode = if options.grayscale {
        IMREAD_GRAYSCALE
    } else {
        IMREAD_COLOR
    };
    let screen = decode_image(screen_image, mode).context("failed to decode screen image")?;
    let template = decode_image(template_image, mode).context("failed to decode template image")?;

    if template.cols() > screen.cols() || template.rows() > screen.rows() {
        bail!(
            "template ({}x{}) is larger than the screen capture ({}x{})",
            template.cols(),
            template.rows(),
            screen.cols(),
            screen.rows()
        );
    }
    match_mats(&screen, &template, options.threshold, options.max_matches)
}

/// Locate `text` inside `screen_image` by synthesizing Hershey-font templates
/// at several scales and both polarities, matching each, and merging the
/// results (best first, overlapping hits deduplicated).
pub fn find_text(
    screen_image: &[u8],
    text: &str,
    options: TemplateMatchOptions,
) -> Result<Vec<TemplateMatch>> {
    validate_threshold(options.threshold)?;
    let text = text.trim();
    if text.is_empty() {
        bail!("text template must not be empty");
    }
    // Text matching is always grayscale: the synthesized template has no color.
    let screen =
        decode_image(screen_image, IMREAD_GRAYSCALE).context("failed to decode screen image")?;

    let mut all = Vec::new();
    for &font_scale in TEXT_FONT_SCALES {
        for inverted in [false, true] {
            let template = render_text_template(text, font_scale, inverted)
                .context("failed to render text template")?;
            if template.cols() > screen.cols() || template.rows() > screen.rows() {
                continue;
            }
            let mut matches =
                match_mats(&screen, &template, options.threshold, options.max_matches)?;
            for hit in &mut matches {
                hit.font_scale = Some(font_scale);
                hit.inverted = Some(inverted);
            }
            all.extend(matches);
        }
    }
    Ok(dedupe_overlapping(all, options.max_matches))
}

/// Render `text` as a grayscale template image (dark-on-light, or
/// light-on-dark when `inverted`) using OpenCV's Hershey font.
fn render_text_template(text: &str, font_scale: f64, inverted: bool) -> Result<Mat> {
    let mut baseline = 0;
    let size = imgproc::get_text_size(text, TEXT_FONT, font_scale, TEXT_THICKNESS, &mut baseline)
        .context("OpenCV getTextSize failed")?;
    if size.width <= 0 || size.height <= 0 {
        bail!("text renders to an empty template");
    }
    let (background, foreground) = if inverted { (0.0, 255.0) } else { (255.0, 0.0) };
    let mut template = Mat::new_size_with_default(
        Size::new(
            size.width + 2 * TEXT_MARGIN,
            size.height + baseline + 2 * TEXT_MARGIN,
        ),
        opencv::core::CV_8UC1,
        Scalar::from(background),
    )
    .context("failed to allocate text template")?;
    imgproc::put_text(
        &mut template,
        text,
        Point::new(TEXT_MARGIN, TEXT_MARGIN + size.height),
        TEXT_FONT,
        font_scale,
        Scalar::from(foreground),
        TEXT_THICKNESS,
        imgproc::LINE_AA,
        false,
    )
    .context("OpenCV putText failed")?;
    Ok(template)
}

/// Core matcher over decoded images: greedy peak extraction with local
/// suppression, best match first.
fn match_mats(
    screen: &Mat,
    template: &Mat,
    threshold: f64,
    max_matches: usize,
) -> Result<Vec<TemplateMatch>> {
    let (template_width, template_height) = (template.cols(), template.rows());
    let mut result = Mat::default();
    imgproc::match_template(
        screen,
        template,
        &mut result,
        imgproc::TM_CCOEFF_NORMED,
        &no_array(),
    )
    .context("OpenCV matchTemplate failed")?;

    let mut matches = Vec::new();
    while matches.len() < max_matches {
        let mut max_val = 0.0f64;
        let mut max_loc = Point::default();
        min_max_loc(
            &result,
            None,
            Some(&mut max_val),
            None,
            Some(&mut max_loc),
            &no_array(),
        )
        .context("OpenCV minMaxLoc failed")?;
        if !max_val.is_finite() || max_val < threshold {
            break;
        }

        matches.push(TemplateMatch {
            x: max_loc.x + template_width / 2,
            y: max_loc.y + template_height / 2,
            confidence: max_val,
            bounds: TemplateMatchBounds {
                x: max_loc.x,
                y: max_loc.y,
                width: template_width as u32,
                height: template_height as u32,
            },
            font_scale: None,
            inverted: None,
        });

        // Suppress a template-sized neighbourhood around the accepted peak so
        // the next iteration finds a distinct region, not the same hit ±1px.
        imgproc::rectangle(
            &mut result,
            Rect::new(
                max_loc.x - template_width / 2,
                max_loc.y - template_height / 2,
                template_width,
                template_height,
            ),
            Scalar::from(f64::NEG_INFINITY),
            imgproc::FILLED,
            imgproc::LINE_8,
            0,
        )
        .context("OpenCV match suppression failed")?;
    }

    Ok(matches)
}

/// Merge matches from multiple template variants: sort by confidence and keep
/// a match only when its centre does not fall inside an already-kept bounds.
fn dedupe_overlapping(mut all: Vec<TemplateMatch>, max_matches: usize) -> Vec<TemplateMatch> {
    all.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut kept: Vec<TemplateMatch> = Vec::new();
    for candidate in all {
        if kept.len() >= max_matches {
            break;
        }
        let overlaps = kept.iter().any(|existing| {
            candidate.x >= existing.bounds.x
                && candidate.x < existing.bounds.x + existing.bounds.width as i32
                && candidate.y >= existing.bounds.y
                && candidate.y < existing.bounds.y + existing.bounds.height as i32
        });
        if !overlaps {
            kept.push(candidate);
        }
    }
    kept
}

fn validate_threshold(threshold: f64) -> Result<()> {
    if !(0.0..=1.0).contains(&threshold) {
        bail!("threshold must be within 0..=1 (got {threshold})");
    }
    Ok(())
}

fn decode_image(bytes: &[u8], mode: i32) -> Result<Mat> {
    let buffer = Vector::<u8>::from_slice(bytes);
    let image = imdecode(&buffer, mode).context("OpenCV imdecode failed")?;
    if image.empty() {
        bail!("image could not be decoded (empty result — unsupported or corrupt format?)");
    }
    Ok(image)
}

#[cfg(test)]
mod tests {
    use super::*;
    use opencv::core::CV_8UC1;
    use opencv::imgcodecs::imencode;

    /// Grayscale test screen with two identical bright squares on black.
    fn synthetic_screen_png(squares: &[(i32, i32)], square: i32) -> Vec<u8> {
        let mut screen =
            Mat::new_rows_cols_with_default(240, 320, CV_8UC1, Scalar::from(0.0)).unwrap();
        for &(x, y) in squares {
            imgproc::rectangle(
                &mut screen,
                Rect::new(x, y, square, square),
                Scalar::from(255.0),
                imgproc::FILLED,
                imgproc::LINE_8,
                0,
            )
            .unwrap();
        }
        encode_png(&screen)
    }

    fn template_png(square: i32) -> Vec<u8> {
        // The template is a square with a small dark margin so correlation has
        // structure to lock onto (a solid image matches everywhere equally).
        let margin = 4;
        let size = square + 2 * margin;
        let mut template =
            Mat::new_rows_cols_with_default(size, size, CV_8UC1, Scalar::from(0.0)).unwrap();
        imgproc::rectangle(
            &mut template,
            Rect::new(margin, margin, square, square),
            Scalar::from(255.0),
            imgproc::FILLED,
            imgproc::LINE_8,
            0,
        )
        .unwrap();
        encode_png(&template)
    }

    fn encode_png(image: &Mat) -> Vec<u8> {
        let mut buffer = Vector::<u8>::new();
        imencode(".png", image, &mut buffer, &Vector::new()).unwrap();
        buffer.to_vec()
    }

    #[test]
    fn finds_template_at_expected_centre() {
        let screen = synthetic_screen_png(&[(100, 60)], 20);
        let template = template_png(20);

        let matches = find_template(&screen, &template, TemplateMatchOptions::default()).unwrap();

        assert_eq!(matches.len(), 1);
        let hit = &matches[0];
        assert!(hit.confidence > 0.99, "confidence was {}", hit.confidence);
        // Template centre = square centre (margin is symmetric).
        assert!((hit.x - 110).abs() <= 1, "x was {}", hit.x);
        assert!((hit.y - 70).abs() <= 1, "y was {}", hit.y);
        assert_eq!(hit.font_scale, None);
    }

    #[test]
    fn finds_multiple_matches_without_duplicates() {
        let screen = synthetic_screen_png(&[(40, 40), (220, 150)], 20);
        let template = template_png(20);

        let matches = find_template(&screen, &template, TemplateMatchOptions::default()).unwrap();

        assert_eq!(matches.len(), 2);
        let mut centres: Vec<(i32, i32)> = matches.iter().map(|hit| (hit.x, hit.y)).collect();
        centres.sort();
        assert!((centres[0].0 - 50).abs() <= 1 && (centres[0].1 - 50).abs() <= 1);
        assert!((centres[1].0 - 230).abs() <= 1 && (centres[1].1 - 160).abs() <= 1);
    }

    #[test]
    fn respects_max_matches_and_threshold() {
        let screen = synthetic_screen_png(&[(40, 40), (220, 150)], 20);
        let template = template_png(20);

        let capped = find_template(
            &screen,
            &template,
            TemplateMatchOptions {
                max_matches: 1,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(capped.len(), 1);

        let impossible = find_template(
            &screen,
            &template,
            TemplateMatchOptions {
                threshold: 1.0,
                ..Default::default()
            },
        );
        // threshold 1.0 is legal; perfect synthetic match may still hit it.
        assert!(impossible.is_ok());
    }

    #[test]
    fn absent_template_returns_no_matches() {
        let screen = synthetic_screen_png(&[], 20);
        let template = template_png(20);

        let matches = find_template(&screen, &template, TemplateMatchOptions::default()).unwrap();
        assert!(matches.is_empty());
    }

    #[test]
    fn rejects_bad_inputs() {
        let screen = synthetic_screen_png(&[(40, 40)], 20);
        let template = template_png(20);

        assert!(
            find_template(b"not an image", &template, TemplateMatchOptions::default()).is_err()
        );
        assert!(find_template(&screen, b"not an image", TemplateMatchOptions::default()).is_err());
        // Oversized template: match the screen against the template.
        assert!(find_template(&template, &screen, TemplateMatchOptions::default()).is_err());
        assert!(find_template(
            &screen,
            &template,
            TemplateMatchOptions {
                threshold: 1.5,
                ..Default::default()
            }
        )
        .is_err());
    }

    /// Paste a rendered text template into a larger screen and expect
    /// find_text to locate it with the right variant metadata.
    fn text_screen_png(text: &str, font_scale: f64, inverted: bool, at: (i32, i32)) -> Vec<u8> {
        let template = render_text_template(text, font_scale, inverted).unwrap();
        let background = if inverted { 0.0 } else { 255.0 };
        let mut screen =
            Mat::new_rows_cols_with_default(300, 400, CV_8UC1, Scalar::from(background)).unwrap();
        let roi_rect = Rect::new(at.0, at.1, template.cols(), template.rows());
        let mut roi = Mat::roi_mut(&mut screen, roi_rect).unwrap();
        template.copy_to(&mut roi).unwrap();
        encode_png(&screen)
    }

    #[test]
    fn finds_text_with_variant_metadata() {
        let screen = text_screen_png("Save", 1.0, false, (120, 90));

        let matches = find_text(
            &screen,
            "Save",
            TemplateMatchOptions {
                threshold: DEFAULT_TEXT_THRESHOLD,
                ..Default::default()
            },
        )
        .unwrap();

        assert!(!matches.is_empty());
        let best = &matches[0];
        assert!(best.confidence > 0.9, "confidence was {}", best.confidence);
        assert_eq!(best.font_scale, Some(1.0));
        assert_eq!(best.inverted, Some(false));
        assert_eq!(best.bounds.x, 120);
        assert_eq!(best.bounds.y, 90);
    }

    #[test]
    fn finds_inverted_text() {
        let screen = text_screen_png("Cancel", 0.75, true, (40, 200));

        let matches = find_text(
            &screen,
            "Cancel",
            TemplateMatchOptions {
                threshold: DEFAULT_TEXT_THRESHOLD,
                ..Default::default()
            },
        )
        .unwrap();

        assert!(!matches.is_empty());
        let best = &matches[0];
        assert_eq!(best.inverted, Some(true));
        assert_eq!(best.font_scale, Some(0.75));
    }

    #[test]
    fn text_matches_are_deduplicated_across_variants() {
        let screen = text_screen_png("OK", 1.0, false, (150, 100));

        let matches = find_text(
            &screen,
            "OK",
            TemplateMatchOptions {
                threshold: 0.5,
                ..Default::default()
            },
        )
        .unwrap();

        // Multiple scales/polarities may fire around the same spot; dedupe
        // must keep them from stacking on one location.
        for (index, hit) in matches.iter().enumerate() {
            for other in &matches[index + 1..] {
                let inside = other.x >= hit.bounds.x
                    && other.x < hit.bounds.x + hit.bounds.width as i32
                    && other.y >= hit.bounds.y
                    && other.y < hit.bounds.y + hit.bounds.height as i32;
                assert!(!inside, "matches {index} and neighbours overlap");
            }
        }
    }

    #[test]
    fn rejects_empty_text() {
        let screen = synthetic_screen_png(&[], 20);
        assert!(find_text(&screen, "   ", TemplateMatchOptions::default()).is_err());
    }
}
