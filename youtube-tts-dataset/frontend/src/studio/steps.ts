import type { DatasetKind, StudioVideo } from "../types";

/** The Studio steps a video moves through, shown in the step header (six for YouTube, four for ElevenLabs). */
export type Step = "import" | "edit" | "preview" | "prepare" | "generate" | "review" | "export";
export type CutView = "edit" | "preview";

export const STEP_ORDER: Step[] = ["import", "edit", "preview", "prepare", "review", "export"];
const EL_STEP_ORDER: Step[] = ["import", "generate", "review", "export"];

/** The steps of a dataset of this kind, in order. */
export const stepOrder = (kind: DatasetKind = "youtube"): Step[] => (kind === "elevenlabs" ? EL_STEP_ORDER : STEP_ORDER);

export const STEP_LABEL: Record<Step, string> = {
  import: "Import",
  edit: "Edit",
  preview: "Preview",
  prepare: "Prepare",
  generate: "Generate",
  review: "Review",
  export: "Export",
};

/**
 * The step the stage shows (spec §4): an upload in flight, no video or a fetching video is Import;
 * awaiting_cut follows the local edit/preview view; queued/running/failed/skipped are Prepare;
 * done is Review, or Export when the user opened it (ignored for any other status).
 * An ElevenLabs batch: awaiting_cut (the plan) and queued/running before the sheet is parsed are Import;
 * queued/running/paused/failed/skipped are Generate; done is Review or Export.
 */
export function studioStep(
  video: StudioVideo | null,
  uploading: boolean,
  view: CutView,
  wantExport: boolean,
  kind: DatasetKind = "youtube",
): Step {
  if (uploading || !video) return "import";
  if (kind === "elevenlabs") {
    switch (video.status) {
      case "fetching":
      case "awaiting_cut":
        return "import";
      case "queued":
      case "running":
        return video.stages.parse ? "generate" : "import";
      case "done":
        return wantExport ? "export" : "review";
      default:
        return "generate";
    }
  }
  switch (video.status) {
    case "fetching":
      return "import";
    case "awaiting_cut":
      return view;
    case "done":
      return wantExport ? "export" : "review";
    default:
      return "prepare";
  }
}
