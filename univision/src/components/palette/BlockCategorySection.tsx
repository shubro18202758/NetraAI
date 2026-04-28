import { ChevronDown } from "lucide-react";
import { useState } from "react";
import clsx from "clsx";
import type { BlockDefinition } from "../../types/block";
import { BlockPaletteItem } from "./BlockPaletteItem";
import { getCategoryColor } from "../../constants/categories";

interface Props {
  category: string;
  blocks: BlockDefinition[];
}

export function BlockCategorySection({ category, blocks }: Props) {
  const [open, setOpen] = useState(true);
  const catColor = getCategoryColor(category);

  return (
    <div className="rounded-md border border-orange-200 bg-white overflow-hidden">
      <button
        className="flex w-full items-center justify-between px-3 py-2.5 text-left group hover:bg-orange-50 transition-colors"
        onClick={() => setOpen((value) => !value)}
        type="button"
      >
        <span className="flex items-center gap-2">
          <div className="h-2.5 w-2.5 rounded-full shrink-0" style={{ backgroundColor: catColor }} />
          <span className="text-[11px] font-bold uppercase tracking-wider text-stone-600 group-hover:text-orange-700 transition-colors">{category}</span>
          <span className="rounded-full bg-orange-100 px-1.5 py-0.5 text-[10px] font-bold text-orange-600">{blocks.length}</span>
        </span>
        <ChevronDown size={14} className={clsx("text-orange-400 transition-transform duration-200", open ? "rotate-0" : "-rotate-90")} />
      </button>
      {open && (
        <div className="space-y-1.5 px-2.5 pb-2.5">
          {blocks.map((block) => (
            <BlockPaletteItem key={block.type} block={block} />
          ))}
        </div>
      )}
    </div>
  );
}
