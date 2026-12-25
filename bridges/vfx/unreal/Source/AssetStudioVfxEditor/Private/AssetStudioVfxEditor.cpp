#include "EditorViewportClient.h"
#include "IAssetViewport.h"
#include "LevelEditor.h"
#include "Modules/ModuleManager.h"
#include "StudioShownScreen.h"

namespace
{
	TSharedPtr<IAssetViewport> LevelView()
	{
		FLevelEditorModule* Editor = FModuleManager::GetModulePtr<FLevelEditorModule>(TEXT("LevelEditor"));
		return Editor ? Editor->GetFirstActiveViewport() : nullptr;
	}
}

class FAssetStudioVfxEditorModule : public IModuleInterface
{
public:
	virtual void StartupModule() override
	{
		FStudioScreenPreview& Preview = FStudioScreenPreview::Get();
		Preview.Add = [this](TSharedRef<SWidget> Widget, int32 Order)
		{
			const TSharedPtr<IAssetViewport> View = LevelView();
			if (!View) return;
			View->AddOverlayWidget(Widget, Order);
			Shown.Add(Widget, View);
		};
		Preview.Remove = [this](TSharedRef<SWidget> Widget)
		{
			TWeakPtr<IAssetViewport> View;
			if (Shown.RemoveAndCopyValue(Widget, View) && View.IsValid()) View.Pin()->RemoveOverlayWidget(Widget);
		};
		Preview.Shape = []() -> float
		{
			const TSharedPtr<IAssetViewport> View = LevelView();
			if (!View) return 0;
			const FEditorViewportClient& Client = View->GetAssetViewportClient();
			return Client.IsAspectRatioConstrained() ? Client.AspectRatio : 0;
		};
	}

	virtual void ShutdownModule() override
	{
		FStudioScreenPreview::Get() = FStudioScreenPreview();
	}

private:
	TMap<TSharedRef<SWidget>, TWeakPtr<IAssetViewport>> Shown;
};

IMPLEMENT_MODULE(FAssetStudioVfxEditorModule, AssetStudioVfxEditor)
