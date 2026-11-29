import { Icon } from "../components/Icon";

/** Export step. Placeholder until Task 4 brings ExportPanel. */
export function ExportPlaceholder({ onBack }: { onBack: () => void }) {
  return (
    <div className="empty stage-pad">
      <Icon name="download" size={28} />
      <p>Export opens here</p>
      <button type="button" className="btn" onClick={onBack}>
        <Icon name="chevronLeft" />
        Back to review
      </button>
    </div>
  );
}
