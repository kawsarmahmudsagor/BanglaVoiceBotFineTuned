import type { ReactNode } from "react";
import { Icon, type IconName } from "./Icon";

/** A card's heading row: icon tile, title, and optional trailing content (counts, actions). */
export function CardHead({ icon, id, children, aside }: { icon: IconName; id?: string; children: ReactNode; aside?: ReactNode }) {
  return (
    <div className="card__head">
      <span className="card__icon" aria-hidden="true">
        <Icon name={icon} size={18} />
      </span>
      <h2 id={id}>{children}</h2>
      {aside}
    </div>
  );
}
