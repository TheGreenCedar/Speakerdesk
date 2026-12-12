//! Native installation conversion, exercised only on an explicit disposable directory.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let directory = std::path::PathBuf::from(args.next().ok_or("model directory required")?);
    let destination = std::path::PathBuf::from(args.next().ok_or("staging file required")?);
    if args.next().is_some() || destination.exists() {
        return Err("expected model directory and unused staging file".into());
    }
    if directory
        .join(speakerdesk_models::mossformer2::THREE_SOURCE_FILE)
        .exists()
    {
        speakerdesk_models::mossformer2::prepare::convert_three_cancellable(
            &directory,
            &destination,
            &std::sync::atomic::AtomicBool::new(false),
        )?;
    } else {
        #[cfg(target_os = "macos")]
        speakerdesk_models::mossformer2::prepare::convert(&directory, &destination)?;
        #[cfg(not(target_os = "macos"))]
        return Err("missing three-speaker checkpoint".into());
    }
    Ok(())
}
