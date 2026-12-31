//! Videos: the same swap with another workflow, for a prompt alone, for a
//! prompt and the picture that the video starts from, or for a prompt and a
//! finished video that gets longer.

use crate::config::{Media, SourceFile, SourceKind, SwapConfig, VideoWorkflow};
use crate::error::SwapError;
use crate::mp4::{self, Mp4};
use crate::workflow::{prepare_api_prompt, set_number, set_source};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// The files that count as a video, in ComfyUI's own and VideoHelperSuite's
/// output.
const VIDEO_EXTENSIONS: &[&str] = &["mp4", "webm", "mkv", "mov", "gif", "webp"];

/// Folder for starting pictures and videos inside ComfyUI's input folder.
const INPUT_FOLDER: &str = "bloomery-swap";

/// The shortest video that can get longer: `ltx-2.5-extend.json` hands the
/// model this many frames from its end.
const EXTEND_FRAMES: u64 = 49;

impl SwapConfig {
    /// This config, set up to make a video. `image` is the picture it starts
    /// from.
    ///
    /// Everything that can be wrong with the request is checked here, before
    /// a swap stops the engine for it.
    pub fn for_video(&self, image: Option<&Path>) -> Result<Self, SwapError> {
        match image {
            Some(path) => {
                let source = Some((path, SourceKind::Picture));
                self.set_up_video("video.picture", &self.video.picture, source)
            }
            None => self.set_up_video("video.text", &self.video.text, None),
        }
    }

    /// This config, set up to make `video` longer. The result is a new file
    /// that holds all of it, and `video` stays as it is.
    pub fn for_longer_video(&self, video: &Path) -> Result<Self, SwapError> {
        let source = Some((video, SourceKind::Video));
        self.set_up_video("video.extend", &self.video.extend, source)
    }

    fn set_up_video(
        &self,
        table: &str,
        workflow: &Option<VideoWorkflow>,
        source: Option<(&Path, SourceKind)>,
    ) -> Result<Self, SwapError> {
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
        if let (Some((path, kind)), Some(node_id)) = (source, workflow.source_node_id) {
            let frames = check_source(path, kind)?;
            cfg.source = Some(SourceFile {
                path: path.to_path_buf(),
                kind,
                node_id,
                frames,
            });
            cfg.sound = workflow.sound;
        }
        cfg.check_workflow()?;
        Ok(cfg)
    }

    fn check_workflow(&self) -> Result<(), SwapError> {
        let mut api = prepare_api_prompt(&self.read_workflow()?, "", self.prompt_node_id)?;
        if let Some(source) = &self.source {
            set_source(&mut api, source.kind, "", source.node_id)?;
        }
        if let Some(sound) = &self.sound {
            set_number(&mut api, sound.frames_node_id, "value", 0)?;
            set_number(&mut api, sound.volume_node_id, "volume", 0)?;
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

/// A picture or video that the workflow can start from, by what is in it.
/// Returns how many frames a video has.
fn check_source(path: &Path, kind: SourceKind) -> Result<u64, SwapError> {
    let noun = match kind {
        SourceKind::Picture => "picture",
        SourceKind::Video => "video",
    };
    let fail = |why: String| SwapError::Config(format!("{noun} {}: {why}", path.display()));
    if !path.is_absolute() {
        return Err(fail("give its full path".into()));
    }
    // A pipe would never end, so look before opening.
    if !path.is_file() {
        return Err(fail("no such file".into()));
    }
    let mut file = std::fs::File::open(path).map_err(|e| fail(e.to_string()))?;
    match kind {
        SourceKind::Picture => {
            let mut head = Vec::new();
            file.take(12)
                .read_to_end(&mut head)
                .map_err(|e| fail(e.to_string()))?;
            match picture_extension(&head) {
                Some(_) => Ok(0),
                None => Err(fail("not a PNG, JPEG or WebP file".into())),
            }
        }
        SourceKind::Video => {
            let video = mp4::read(&mut file).map_err(fail)?;
            check_video(&video).map_err(fail)?;
            Ok(video.frames)
        }
    }
}

/// ComfyUI finds each of these out only once the new part is made.
fn check_video(video: &Mp4) -> Result<(), String> {
    if video.frames < EXTEND_FRAMES {
        Err(format!(
            "it has {} frames, and going on from it takes at least {EXTEND_FRAMES}",
            video.frames
        ))
    } else if !video.has_sound {
        Err("it has no sound, and the new part would have".into())
    } else if video.turned {
        Err("it is stored on its side, as phones do; save it upright first".into())
    } else {
        Ok(())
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

/// A starting picture or video, copied to where ComfyUI may read it: its
/// loaders take only files in its own folders. The copy goes away with this
/// value.
pub(crate) struct InputCopy {
    path: PathBuf,
    /// What the loading node calls it.
    pub(crate) name: String,
}

impl InputCopy {
    pub(crate) fn new(comfy_dir: &Path, source: &SourceFile) -> Result<Self, SwapError> {
        let from = &source.path;
        let fail = |e: std::io::Error| {
            SwapError::Io(format!("could not hand ComfyUI {}: {e}", from.display()))
        };
        let extension = match source.kind {
            SourceKind::Picture => {
                let mut head = Vec::new();
                std::fs::File::open(from)
                    .and_then(|file| file.take(12).read_to_end(&mut head))
                    .map_err(fail)?;
                picture_extension(&head).ok_or_else(|| {
                    SwapError::Config(format!(
                        "picture {}: not a PNG, JPEG or WebP file",
                        from.display()
                    ))
                })?
            }
            SourceKind::Video => "mp4",
        };
        let folder = comfy_dir.join("input").join(INPUT_FOLDER);
        std::fs::create_dir_all(&folder).map_err(fail)?;
        let file = format!("start-{}-{}.{extension}", std::process::id(), fresh_seed());
        let copy = Self {
            path: folder.join(&file),
            name: format!("{INPUT_FOLDER}/{file}"),
        };
        std::fs::copy(from, &copy.path).map_err(fail)?;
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
