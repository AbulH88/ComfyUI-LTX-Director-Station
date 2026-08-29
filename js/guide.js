import { app } from "../../scripts/app.js";

// LTX Director Guide (Station) is a pure pass-through processor node.
// Adapted from LTX-2.5-Director/js/ltx_director_guide.js (GPL-3.0);
// only the targeted node id differs.
app.registerExtension({
    name: "LTX.DirectorStation.Guide",
    async nodeCreated(node) {
        if (node.comfyClass !== "LTXDirectorGuideStation") return;

        // retake_mode is auto-detected from the timeline data, so keep it hidden.
        const w = node.widgets?.find(x => x.name === "retake_mode");
        if (w) {
            w.hidden = true;
            if (!w.options) w.options = {};
            w.options.hidden = true;
            if (!window.LiteGraph || !window.LiteGraph.vueNodesMode) {
                w.computeSize = () => [0, -4];
                w.draw = () => { };
            }
            if (w.element) w.element.style.display = "none";
        }
    },
});
