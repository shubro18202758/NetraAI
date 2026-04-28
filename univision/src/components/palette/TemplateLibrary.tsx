import { STARTER_TEMPLATES } from "../../constants/templates";
import { useGraphStore } from "../../store/graphStore";

export function TemplateLibrary() {
  const setGraph = useGraphStore((state) => state.setGraph);

  return (
    <section className="rounded-lg border border-yellow-300 bg-yellow-50 p-4 shadow-md shadow-yellow-200/30">
      <h2 className="text-[10px] font-bold uppercase tracking-[0.25em] text-yellow-700">Starter Blueprints</h2>
      <div className="mt-3 space-y-2">
        {STARTER_TEMPLATES.map((template) => (
          <button
            key={template.project.name}
            className="w-full rounded-lg border border-yellow-200 bg-white p-4 text-left transition hover:border-orange-400 hover:bg-orange-50 hover:shadow-md hover:shadow-orange-200/30 group"
            onClick={() => setGraph(template)}
            type="button"
          >
            <p className="text-[11px] font-bold text-stone-800 group-hover:text-orange-700 transition-colors">{template.project.name}</p>
            <p className="mt-1 text-[10px] text-stone-500">Load pipeline blueprint</p>
          </button>
        ))}
      </div>
    </section>
  );
}
