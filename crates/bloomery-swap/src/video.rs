//! Videos: the same swap with another workflow, for a prompt alone or for a
//! prompt and the picture that the video starts from.

use crate::config::{Media, SwapConfig};
use crate::error::SwapError;
use crate::workflow::{prepare_api_prompt, set_image};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// The files that count as a video, in ComfyUI's own and VideoHelperSuite's
/// output.
const VIDEO_EXTENSIONS: &[&str] = &["mp4", "webm", "mkv", "mov", "gif", "webp"];

/// Folder for starting pictures inside ComfyUI's input folder.
const INPUT_FOLDER: &str = "bloomery-swap";

impl SwapConfig {
    /// This config, set up to make a video. `image` is the picture it starts
    /// from.
    ///
    /// Everything that can be wrong with the request is checked here, before
    /// a swap stops the engine for it.
    pub fn for_video(&self, image: Option<&Path>) -> Result<Self, SwapError> {
        let (table, workflow) = match image {
            Some(_) => ("video.picture", &self.video.picture),
            None => ("video.text", &self.video.text),
        };
        let workflow = workflow.as_ref().ok_or_else(|| {
            SwapError::Config(format!(
                "no workflow for this kind of video: set [{table}] in swap.toml"
            ))
        })?;
        let mut cfg = self.clone();
        cfg.media = Media::Video;
        cfg.comfy_workflow = workflow.workflow.clone();
        cfg.prompt_node_id = workflow.prompt_node_id;
        cfg.comfy_args = self.video.comfy_args.clone();
        if let Some(secs) = self.video.generate_wait_secs {
            cfg.generate_wait_secs = secs;
        }
        if let (Some(image), Some(node_id)) = (image, workflow.image_node_id) {
            check_picture(image)?;
            cfg.source_image = Some((image.to_path_buf(), node_id));
        }
        cfg.check_workflow()?;
        Ok(cfg)
    }

    fn check_workflow(&self) -> Result<(), SwapError> {
        let mut api = prepare_api_prompt(&self.read_workflow()?, "", self.prompt_node_id)?;
        if let Some((_, node_id)) = &self.source_image {
            set_image(&mut api, "", *node_id)?;
        }
        Ok(())
    }

    pub(crate) fn read_workflow(&self) -> Result<String, SwapError> {
        std::fs::read_to_string(&self.comfy_workflow).map_err(|e| {
            SwapError::Workflow(format!(
                "could not read workflow {}: {e}",
                self.comfy_workflow.display()
            ))
        })
    }
}

/// A PNG, JPEG or WebP file that can be read, by its first bytes.
fn check_picture(path: &Path) -> Result<(), SwapError> {
    let fail = |why: String| SwapError::Config(format!("picture {}: {why}", path.display()));
    if !path.is_absolute() {
        return Err(fail("give its full path".into()));
    }
    // A pipe would never end, so look before opening.
    if !path.is_file() {
        return Err(fail("no such file".into()));
    }
    let mut head = Vec::new();
    std::fs::File::open(path)
        .and_then(|file| file.take(12).read_to_end(&mut head))
        .map_err(|e| fail(e.to_string()))?;
    match picture_extension(&head) {
        Some(_) => Ok(()),
        None => Err(fail("not a PNG, JPEG or WebP file".into())),
    }
}

fn picture_extension(head: &[u8]) -> Option<&'static str> {
    if head.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("png")
    } else if head.starts_with(b"\xff\xd8\xff") {
        Some("jpg")
    } else if head.starts_with(b"RIFF") && head.get(8..12) == Some(b"WEBP") {
        Some("webp")
    } else {
        None
    }
}

/// A starting picture, copied to where ComfyUI may read it: `LoadImage` takes
/// only files in ComfyUI's own folders. The copy goes away with this value.
pub(crate) struct InputCopy {
    path: PathBuf,
    /// What the `LoadImage` node calls it.
    pub(crate) name: String,
}

impl InputCopy {
    pub(crate) fn new(comfy_dir: &Path, picture: &Path) -> Result<Self, SwapError> {
        let fail = |e: std::io::Error| {
            SwapError::Io(format!("could not hand ComfyUI {}: {e}", picture.display()))
        };
        let bytes = std::fs::read(picture).map_err(fail)?;
        let extension = picture_extension(&bytes).ok_or_else(|| {
            SwapError::Config(format!(
                "picture {}: not a PNG, JPEG or WebP file",
                picture.display()
            ))
        })?;
        let folder = comfy_dir.join("input").join(INPUT_FOLDER);
        std::fs::create_dir_all(&folder).map_err(fail)?;
        let file = format!("start-{}-{}.{extension}", std::process::id(), fresh_seed());
        let copy = Self {
            path: folder.join(&file),
            name: format!("{INPUT_FOLDER}/{file}"),
        };
        std::fs::write(&copy.path, bytes).map_err(fail)?;
        Ok(copy)
    }
}

impl Drop for InputCopy {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// A seed that differs from one video to the next. Below 2^53, so that
/// ComfyUI's web page can show it exactly.
pub(crate) fn fresh_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    nanos % (1 << 53)
}

pub(crate) fn is_video(filename: &str) -> bool {
    Path::new(filename)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| VIDEO_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
}
