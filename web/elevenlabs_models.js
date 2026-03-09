import { app } from "/scripts/app.js";

const NODE_NAME = "DrViJElevenLabsModelsList";

function showToast(severity, summary, detail) {
    if (app.extensionManager?.toast?.add) {
        app.extensionManager.toast.add({
            severity,
            summary,
            detail,
            life: severity === "error" ? 6000 : 3000,
        });
        return;
    }
    // Fallback for older frontend builds.
    console.log(`[${summary}] ${detail}`);
}

async function fetchModelIds(apiKey) {
    const response = await fetch("/drvij/elevenlabs/models", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ api_key: apiKey }),
    });

    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
        throw new Error(payload.error || `HTTP ${response.status}`);
    }

    const modelIds = payload.model_ids;
    if (!Array.isArray(modelIds) || modelIds.length === 0) {
        throw new Error("No models returned by ElevenLabs");
    }

    return modelIds;
}

app.registerExtension({
    name: "DrViJ.elevenlabs.models",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_NAME) {
            return;
        }

        const originalOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = originalOnNodeCreated
                ? originalOnNodeCreated.apply(this, arguments)
                : undefined;

            // Avoid adding duplicate button on reload/reconfigure.
            const existing = this.widgets?.find((w) => w.name === "Load models");
            if (existing) {
                return result;
            }

            const apiKeyWidget = this.widgets?.find((w) => w.name === "api_key");
            const modelWidget = this.widgets?.find((w) => w.name === "model_id");
            if (!apiKeyWidget || !modelWidget) {
                return result;
            }

            let loading = false;
            const loadModels = async () => {
                if (loading) {
                    return;
                }
                const apiKey = `${apiKeyWidget.value || ""}`.trim();
                if (!apiKey) {
                    showToast("warn", "ElevenLabs", "Set api_key first");
                    return;
                }

                loading = true;
                const oldButtonName = buttonWidget.name;
                buttonWidget.name = "Loading...";
                this.setDirtyCanvas(true, true);

                try {
                    const modelIds = await fetchModelIds(apiKey);
                    modelWidget.options = modelWidget.options || {};
                    modelWidget.options.values = modelIds;
                    if (!modelIds.includes(modelWidget.value)) {
                        modelWidget.value = modelIds[0];
                    }

                    this.setDirtyCanvas(true, true);
                    app.graph?.setDirtyCanvas(true, true);
                    showToast("info", "ElevenLabs", `Loaded ${modelIds.length} models`);
                } catch (error) {
                    showToast(
                        "error",
                        "ElevenLabs",
                        error?.message || "Failed to load models"
                    );
                } finally {
                    buttonWidget.name = oldButtonName;
                    loading = false;
                    this.setDirtyCanvas(true, true);
                }
            };

            const buttonWidget = this.addWidget(
                "button",
                "Load models",
                null,
                () => {
                    void loadModels();
                },
                { serialize: false }
            );

            return result;
        };
    },
});
