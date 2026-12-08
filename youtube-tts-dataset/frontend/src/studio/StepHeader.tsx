import { Icon } from "../components/Icon";
import { STEP_LABEL, STEP_ORDER, type Step } from "./steps";

interface Props {
  current: Step;
  /** The steps of this dataset's kind (stepOrder(kind)); the YouTube six by default. */
  order?: Step[];
  /** Steps the user may move to from here (Edit/Preview while awaiting_cut, Review/Export when done). */
  onGo?: Partial<Record<Step, () => void>>;
}

/** The steps as one connected sequence: done in --ok, the current one in accent, the rest muted. */
export function StepHeader({ current, order = STEP_ORDER, onGo = {} }: Props) {
  const at = order.indexOf(current);
  return (
    <nav className="steps" aria-label="Steps">
      <ol className="steps__list">
        {order.map((s, i) => {
          const state = i < at ? "done" : i === at ? "current" : "next";
          const go = s !== current ? onGo[s] : undefined;
          const body = (
            <>
              <span className="steps__node" aria-hidden="true">
                {state === "done" ? <Icon name="check" size={14} /> : i + 1}
              </span>
              <span className="steps__label">{STEP_LABEL[s]}</span>
              {state === "done" && <span className="visually-hidden"> (done)</span>}
            </>
          );
          return (
            <li key={s} className={`steps__item steps__item--${state}`}>
              {go ? (
                <button type="button" className="steps__btn" onClick={go}>
                  {body}
                </button>
              ) : (
                <span className="steps__btn" aria-current={state === "current" ? "step" : undefined}>
                  {body}
                </span>
              )}
            </li>
          );
        })}
      </ol>
    </nav>
  );
}
