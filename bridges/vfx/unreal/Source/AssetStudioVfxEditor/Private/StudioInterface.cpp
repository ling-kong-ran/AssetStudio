#include "StudioInterface.h"

#include "AssetRegistry/AssetRegistryModule.h"
#include "Blueprint/WidgetBlueprintGeneratedClass.h"
#include "Blueprint/WidgetTree.h"
#include "Components/PanelSlot.h"
#include "Components/PanelWidget.h"
#include "EdGraphSchema_K2.h"
#include "Engine/Font.h"
#include "Engine/FontFace.h"
#include "Engine/Texture2D.h"
#include "Framework/Application/SlateApplication.h"
#include "HAL/FileManager.h"
#include "ImageCore.h"
#include "ImageUtils.h"
#include "Internationalization/StringTable.h"
#include "Internationalization/StringTableCore.h"
#include "Internationalization/Text.h"
#include "JsonObjectConverter.h"
#include "Kismet2/BlueprintEditorUtils.h"
#include "Kismet2/CompilerResultsLog.h"
#include "Kismet2/KismetEditorUtilities.h"
#include "Logging/TokenizedMessage.h"
#include "Misc/FeedbackContext.h"
#include "Misc/FileHelper.h"
#include "Misc/PackageName.h"
#include "Misc/Paths.h"
#include "Serialization/JsonSerializer.h"
#include "StudioWidget.h"
#include "Styling/SlateBrush.h"
#include "UObject/Package.h"
#include "UObject/SavePackage.h"
#include "UObject/StrongObjectPtr.h"
#include "WidgetBlueprint.h"

namespace
{
	using FFields = TSharedPtr<FJsonObject>;

	class FBuilder
	{
	public:
		FString Problem;
		TArray<TStrongObjectPtr<UObject>> Made;

		FBuilder(const FString& InSource) : Source(InSource) {}

		void Asset(const FJsonObject& Row)
		{
			const FString Kind = Row.GetStringField(TEXT("kind"));
			if (Kind == TEXT("texture")) Texture(Row);
			else if (Kind == TEXT("font")) Font(Row);
			else if (Kind == TEXT("strings")) Strings(Row);
			else if (Kind == TEXT("object")) Object(Row);
			else if (Kind == TEXT("widget")) Widget(Row);
			else Fail(FString::Printf(TEXT("the plugin does not know the kind of asset \"%s\"; it needs a newer version"), *Kind));
		}

		/** Nothing when one of the files is locked, as those of a version control are until they are checked out. */
		void Save()
		{
			const auto FileOf = [](const UObject& One) { return FPackageName::LongPackageNameToFilename(One.GetPackage()->GetName(), FPackageName::GetAssetPackageExtension()); };
			TArray<FString> Locked;
			for (const TStrongObjectPtr<UObject>& One : Made)
			{
				if (IFileManager::Get().IsReadOnly(*FileOf(*One))) Locked.Add(One->GetPackage()->GetName());
			}
			if (!Locked.IsEmpty()) return Fail(FString::Printf(TEXT("these assets are read-only, check them out first: %s"), *FString::Join(Locked, TEXT(", "))));
			for (const TStrongObjectPtr<UObject>& One : Made)
			{
				UPackage* Package = One->GetPackage();
				FSavePackageArgs Args;
				Args.TopLevelFlags = RF_Public | RF_Standalone;
				Args.Error = GWarn;
				if (!UPackage::SavePackage(Package, One.Get(), *FileOf(*One), Args))
				{
					return Fail(FString::Printf(TEXT("%s could not be saved"), *Package->GetName()));
				}
			}
		}

	private:
		FString Source;  // folder of the file

		void Fail(const FString& What)
		{
			if (Problem.IsEmpty()) Problem = What;
		}

		/** The asset at a path, as it is or new. */
		template <typename T>
		T* Take(const FString& Path, UClass* Class = T::StaticClass())
		{
			const FString Name = FPackageName::GetShortName(Path);
			UObject* There = LoadObject<UObject>(nullptr, *(Path + TEXT(".") + Name), nullptr, LOAD_NoWarn | LOAD_Quiet);
			if (There && There->GetClass() != Class)
			{
				Fail(FString::Printf(TEXT("%s is there already and is a %s"), *Path, *There->GetClass()->GetName()));
				return nullptr;
			}
			T* Out = There ? CastChecked<T>(There) : NewObject<T>(CreatePackage(*Path), Class, *Name, RF_Public | RF_Standalone | RF_Transactional);
			Keep(Out, !There);
			return Out;
		}

		void Keep(UObject* One, bool bNew)
		{
			if (bNew) FAssetRegistryModule::AssetCreated(One);
			One->MarkPackageDirty();
			Made.Emplace(One);
		}

		// ---------------------------------------------------------------------------------------------- properties
		/** The first name in a value that its type does not have, which the converter would pass over. */
		static FString NotIn(const FJsonValue& Value, const FProperty& Property)
		{
			if (const FArrayProperty* List = CastField<FArrayProperty>(&Property))
			{
				if (Value.Type == EJson::Array) for (const TSharedPtr<FJsonValue>& One : Value.AsArray())
				{
					if (const FString Name = NotIn(*One, *List->Inner); !Name.IsEmpty()) return Name;
				}
				return FString();
			}
			const FStructProperty* Struct = CastField<FStructProperty>(&Property);
			if (!Struct || Value.Type != EJson::Object) return FString();
			for (const auto& Pair : Value.AsObject()->Values)
			{
				const FProperty* Field = Struct->Struct->FindPropertyByName(FName(*Pair.Key));
				if (!Field) return FString(*Pair.Key);
				if (const FString Name = NotIn(*Pair.Value, *Field); !Name.IsEmpty()) return Name;
			}
			return FString();
		}

		bool Set(UObject& Target, const FString& Name, const TSharedPtr<FJsonValue>& Value)
		{
			FProperty* Property = Target.GetClass()->FindPropertyByName(*Name);
			if (!Property)
			{
				Fail(FString::Printf(TEXT("%s has no property %s"), *Target.GetClass()->GetName(), *Name));
				return false;
			}
			const auto Import = FJsonObjectConverter::CustomImportCallback::CreateLambda([this](const TSharedPtr<FJsonValue>& From, FProperty* To, void* Into)
			{
				// A brush is what the file says of it. The styles of the engine's controls come with pictures.
				const FStructProperty* Struct = CastField<FStructProperty>(To);
				if (Struct && Struct->Struct == FSlateBrush::StaticStruct()) *static_cast<FSlateBrush*>(Into) = FSlateBrush();
				if (From->Type != EJson::String) return false;
				const FString Text = From->AsString();
				if (const FTextProperty* Words = CastField<FTextProperty>(To))
				{
					FText Read;
					if (!FTextStringHelper::ReadFromBuffer(*Text, Read)) Fail(FString::Printf(TEXT("no text: %s"), *Text));
					Words->SetPropertyValue(Into, Read);
					return true;
				}
				if (const FObjectPropertyBase* Link = CastField<FObjectPropertyBase>(To))
				{
					UObject* There = Text.IsEmpty() ? nullptr : StaticLoadObject(Link->PropertyClass, nullptr, *Text, nullptr, LOAD_NoWarn | LOAD_Quiet);
					if (!There && !Text.IsEmpty()) Fail(FString::Printf(TEXT("%s is not there"), *Text));
					Link->SetObjectPropertyValue(Into, There);
					return true;
				}
				return false;
			});
			FText Reason;
			const FString Unknown = NotIn(*Value, *Property);
			if (!Unknown.IsEmpty()) Fail(FString::Printf(TEXT("%s.%s has nothing named %s"), *Target.GetClass()->GetName(), *Name, *Unknown));
			else if (!FJsonObjectConverter::JsonValueToUProperty(Value, Property, Property->ContainerPtrToValuePtr<void>(&Target), 0, 0, false, &Reason, &Import))
			{
				Fail(FString::Printf(TEXT("%s.%s: %s"), *Target.GetClass()->GetName(), *Name, *Reason.ToString()));
			}
			return Problem.IsEmpty();
		}

		bool SetAll(UObject& Target, const FJsonObject& Row, const TCHAR* Field)
		{
			const FFields* Values;
			if (!Row.TryGetObjectField(Field, Values)) return true;
			for (const auto& Pair : (*Values)->Values) if (!Set(Target, FString(*Pair.Key), Pair.Value)) return false;
			return true;
		}

		// ---------------------------------------------------------------------------------------------- simple assets
		void Texture(const FJsonObject& Row)
		{
			FImage Image;
			const FString File = Source / Row.GetStringField(TEXT("file"));
			if (!FImageUtils::LoadImage(*File, Image)) return Fail(FString::Printf(TEXT("%s is no picture"), *File));
			Image.ChangeFormat(ERawImageFormat::BGRA8, EGammaSpace::sRGB);
			UTexture2D* Out = Take<UTexture2D>(Row.GetStringField(TEXT("path")));
			if (!Out) return;
			Out->PreEditChange(nullptr);
			Out->Source.Init(Image);
			Out->SRGB = true;
			Out->CompressionSettings = TC_EditorIcon;
			Out->LODGroup = TEXTUREGROUP_UI;
			Out->AddressX = Out->AddressY = TA_Clamp;
			Out->NeverStream = true;
			Out->MipGenSettings = TMGS_SimpleAverage;  // a picture may be shown much smaller than it is
			if (SetAll(*Out, Row, TEXT("props"))) Out->PostEditChange();
		}

		void Font(const FJsonObject& Row)
		{
			TArray<FTypefaceEntry> Faces;
			TArray<FName> Own;  // for the game to fill: they stay as they were filled
			for (const TSharedPtr<FJsonValue>& Value : Row.GetArrayField(TEXT("faces")))
			{
				const FJsonObject& One = *Value->AsObject();
				if (!One.HasField(TEXT("file")))
				{
					Own.Add(*One.GetStringField(TEXT("name")));
					continue;
				}
				TArray<uint8> Data;
				const FString File = Source / One.GetStringField(TEXT("file"));
				if (!FFileHelper::LoadFileToArray(Data, *File)) return Fail(FString::Printf(TEXT("%s is not there"), *File));
				UFontFace* Face = Take<UFontFace>(One.GetStringField(TEXT("path")));
				if (!Face) return;
				Face->FontFaceData->SetData(MoveTemp(Data));
				Face->Hinting = EFontHinting::None;  // as browsers draw it
				Face->LoadingPolicy = EFontLoadingPolicy::Inline;
				Face->CacheSubFaces();
				if (FSlateApplication::IsInitialized()) Face->PostEditChange();  // has the letters drawn anew, which an editor without a window does not draw
				FTypefaceEntry& Entry = Faces.Emplace_GetRef(*One.GetStringField(TEXT("name")));
				Entry.Font = FFontData(Face);
			}
			UFont* Whole = Take<UFont>(Row.GetStringField(TEXT("path")));
			if (!Whole) return;
			Whole->FontCacheType = EFontCacheType::Runtime;
			FCompositeFont& Letters = Whole->GetMutableInternalCompositeFont();
			const bool bAllOwn = Faces.IsEmpty();
			for (const FTypefaceEntry& There : Letters.DefaultTypeface.Fonts) if (bAllOwn || Own.Contains(There.Name)) Faces.Add(There);
			Letters.DefaultTypeface.Fonts = MoveTemp(Faces);
			// For letters that the fonts lack. Without it a game shows boxes. Another one that was set here stays.
			if (Letters.FallbackTypeface.Typeface.Fonts.IsEmpty())
			{
				const UFontFace* Other = LoadObject<UFontFace>(nullptr, TEXT("/Engine/EngineFonts/Faces/DroidSansFallback.DroidSansFallback"));
				if (!Other) return Fail(TEXT("The engine's font DroidSansFallback is not there"));
				Letters.FallbackTypeface.Typeface.Fonts.Emplace_GetRef(TEXT("Regular")).Font = FFontData(Other);
			}
			Whole->PostEditChange();
		}

		void Strings(const FJsonObject& Row)
		{
			UStringTable* Table = Take<UStringTable>(Row.GetStringField(TEXT("path")));
			if (!Table) return;
			const FStringTableRef Entries = Table->GetMutableStringTable();
			Entries->ClearSourceStrings();
			Entries->SetNamespace(Row.GetStringField(TEXT("namespace")));
			for (const auto& Pair : Row.GetObjectField(TEXT("entries"))->Values) Entries->SetSourceString(FString(*Pair.Key), Pair.Value->AsString(), FString());
		}

		void Object(const FJsonObject& Row)
		{
			UClass* Class = LoadClass<UObject>(nullptr, *Row.GetStringField(TEXT("class")));
			if (!Class) return Fail(FString::Printf(TEXT("the plugin has no %s"), *Row.GetStringField(TEXT("class"))));
			UObject* One = Take<UObject>(Row.GetStringField(TEXT("path")), Class);
			if (One && SetAll(*One, Row, TEXT("props"))) One->PostEditChange();
		}

		// ---------------------------------------------------------------------------------------------- widget blueprints
		UWidget* Tree(UWidgetTree& Into, const FJsonObject& Row)
		{
			const FString Name = Row.GetStringField(TEXT("name")), Type = Row.GetStringField(TEXT("class"));
			UClass* Class = LoadClass<UWidget>(nullptr, *Type);
			if (!Class)
			{
				Fail(FString::Printf(TEXT("there is no widget %s"), *Type));
				return nullptr;
			}
			UWidget* Out = Into.ConstructWidget<UWidget>(Class, *Name);
			Out->bIsVariable = Row.HasField(TEXT("variable")) && Row.GetBoolField(TEXT("variable"));
			if (Row.HasField(TEXT("label"))) Out->SetDisplayLabel(Row.GetStringField(TEXT("label")));
			if (!SetAll(*Out, Row, TEXT("props"))) return nullptr;
			const TArray<TSharedPtr<FJsonValue>>* Children;
			if (!Row.TryGetArrayField(TEXT("children"), Children)) return Out;
			UPanelWidget* Panel = Cast<UPanelWidget>(Out);
			for (const TSharedPtr<FJsonValue>& Value : *Children)
			{
				UWidget* Child = Tree(Into, *Value->AsObject());
				if (!Child) return nullptr;
				UPanelSlot* Slot = Panel ? Panel->AddChild(Child) : nullptr;
				if (!Slot)
				{
					Fail(FString::Printf(TEXT("%s has no room for %s"), *Name, *Child->GetName()));
					return nullptr;
				}
				if (!SetAll(*Slot, *Value->AsObject(), TEXT("slot"))) return nullptr;
			}
			return Out;
		}

		UWidgetBlueprint* Blueprint(const FString& Path, UClass* Parent)
		{
			const FString Name = FPackageName::GetShortName(Path);
			UObject* There = LoadObject<UObject>(nullptr, *(Path + TEXT(".") + Name), nullptr, LOAD_NoWarn | LOAD_Quiet);
			UWidgetBlueprint* Out = Cast<UWidgetBlueprint>(There);
			if (There && !Out)
			{
				Fail(FString::Printf(TEXT("%s is there already and is a %s"), *Path, *There->GetClass()->GetName()));
				return nullptr;
			}
			if (!Out)
			{
				Out = CastChecked<UWidgetBlueprint>(FKismetEditorUtilities::CreateBlueprint(Parent, CreatePackage(*Path), *Name, BPTYPE_Normal,
					UWidgetBlueprint::StaticClass(), UWidgetBlueprintGeneratedClass::StaticClass(), "AssetStudio"));
			}
			else if (Out->ParentClass != Parent)
			{
				Out->ParentClass = Parent;
				FBlueprintEditorUtils::RefreshAllNodes(Out);
			}
			Keep(Out, !There);
			return Out;
		}

		void Widget(const FJsonObject& Row)
		{
			const FString Path = Row.GetStringField(TEXT("path"));
			UClass* Parent = LoadClass<UStudioWidget>(nullptr, *Row.GetStringField(TEXT("parent")));
			if (!Parent) return Fail(FString::Printf(TEXT("the plugin has no %s"), *Row.GetStringField(TEXT("parent"))));
			UWidgetBlueprint* Out = Blueprint(Path, Parent);
			if (!Out) return;

			TArray<UWidget*> Old;
			ForEachObjectWithOuter(Out->WidgetTree, [&](UObject* One) { if (UWidget* Widget = Cast<UWidget>(One)) Old.Add(Widget); }, EGetObjectsFlags::None);
			for (UWidget* Widget : Old) Widget->Rename(nullptr, GetTransientPackage(), REN_DontCreateRedirectors | REN_NonTransactional | REN_DoNotDirty);
			Out->WidgetTree->RootWidget = Tree(*Out->WidgetTree, *Row.GetObjectField(TEXT("tree")));
			if (!Out->WidgetTree->RootWidget) return;
			TSet<FName> Names;
			Out->WidgetTree->ForEachWidget([&](UWidget* Widget) { Names.Add(Widget->GetFName()); });
			TArray<FName> Known;
			Out->WidgetVariableNameToGuidMap.GetKeys(Known);
			for (const FName Name : Known) if (!Names.Contains(Name)) Out->OnVariableRemoved(Name);
			for (const FName Name : Names)
			{
				if (Out->WidgetVariableNameToGuidMap.Contains(Name)) continue;
				Out->OnVariableAdded(Name);
				Out->WidgetVariableNameToGuidMap[Name] = FGuid::NewDeterministicGuid(Path / Name.ToString());
			}

			const TArray<FStudioSetting> Settings = Variables(*Out, Row);
			if (!Problem.IsEmpty()) return;
			FBlueprintEditorUtils::MarkBlueprintAsStructurallyModified(Out);
			Compile(*Out);
			if (!Problem.IsEmpty()) return;

			UStudioWidget* Defaults = CastChecked<UStudioWidget>(Out->GeneratedClass->GetDefaultObject());
			if (!SetAll(*Defaults, Row, TEXT("defaults"))) return;
			Defaults->Settings = Settings;
			for (const FStudioSetting& Setting : Settings)
			{
				UObject* From = Place(*Out, Setting);
				const FProperty* To = Defaults->GetClass()->FindPropertyByName(Setting.Variable);
				const FProperty* Property = From->GetClass()->FindPropertyByName(Setting.Property);
				if (!UStudioWidget::Copy(*Property, *From, *To, *Defaults)) return Fail(FString::Printf(TEXT("%s: %s cannot be a variable"), *Path, *Setting.Property.ToString()));
			}
			Out->Modify();
		}

		static UObject* Place(const UWidgetBlueprint& Blueprint, const FStudioSetting& Setting)
		{
			UWidget* Widget = Blueprint.WidgetTree->FindWidget(FName(Setting.Widget));
			return !Widget ? nullptr : Setting.bSlot ? static_cast<UObject*>(Widget->Slot) : Widget;
		}

		/** A variable for everything that is different from one use of the part to the next. Those that people added stay. */
		TArray<FStudioSetting> Variables(UWidgetBlueprint& Blueprint, const FJsonObject& Row)
		{
			TArray<FStudioSetting> Out;
			TSet<FName> Wanted;
			const TArray<TSharedPtr<FJsonValue>>* Rows;
			if (Row.TryGetArrayField(TEXT("variables"), Rows))
			{
				for (const TSharedPtr<FJsonValue>& Value : *Rows)
				{
					const FJsonObject& One = *Value->AsObject();
					FStudioSetting& Setting = Out.AddDefaulted_GetRef();
					Setting.Variable = *One.GetStringField(TEXT("name"));
					Setting.Widget = One.GetStringField(TEXT("widget"));
					Setting.Property = *One.GetStringField(TEXT("property"));
					Setting.bSlot = One.GetBoolField(TEXT("slot"));
					Wanted.Add(Setting.Variable);
					const UObject* Target = Place(Blueprint, Setting);
					const FProperty* Property = Target ? Target->GetClass()->FindPropertyByName(Setting.Property) : nullptr;
					FEdGraphPinType Type;
					if (!Property || !GetDefault<UEdGraphSchema_K2>()->ConvertPropertyToPinType(Property, Type))
					{
						Fail(FString::Printf(TEXT("%s: %s of %s cannot be a variable"), *Blueprint.GetName(), *Setting.Property.ToString(), *Setting.Widget));
						return Out;
					}
					const int32 There = FBlueprintEditorUtils::FindNewVariableIndex(&Blueprint, Setting.Variable);
					if (There == INDEX_NONE) FBlueprintEditorUtils::AddMemberVariable(&Blueprint, Setting.Variable, Type);
					else if (Blueprint.NewVariables[There].VarType != Type) FBlueprintEditorUtils::ChangeMemberVariableType(&Blueprint, Setting.Variable, Type);
					FBlueprintEditorUtils::SetBlueprintOnlyEditableFlag(&Blueprint, Setting.Variable, false);
					FBlueprintEditorUtils::SetBlueprintVariableCategory(&Blueprint, Setting.Variable, nullptr, FText::FromString(One.GetStringField(TEXT("category"))), true);
				}
			}
			const UStudioWidget* Before = Blueprint.GeneratedClass ? Cast<UStudioWidget>(Blueprint.GeneratedClass->GetDefaultObject()) : nullptr;
			if (Before)
			{
				for (const FStudioSetting& Setting : TArray<FStudioSetting>(Before->Settings))
				{
					if (!Wanted.Contains(Setting.Variable)) FBlueprintEditorUtils::RemoveMemberVariable(&Blueprint, Setting.Variable);
				}
			}
			return Out;
		}

		void Compile(UWidgetBlueprint& Blueprint)
		{
			FCompilerResultsLog Results;
			Results.bSilentMode = true;
			FKismetEditorUtilities::CompileBlueprint(&Blueprint, EBlueprintCompileOptions::SkipGarbageCollection, &Results);
			if (Results.NumErrors == 0 && Blueprint.Status != BS_Error) return;
			FString Said;
			for (const TSharedRef<FTokenizedMessage>& Message : Results.Messages) Said += TEXT(" ") + Message->ToText().ToString();
			Fail(FString::Printf(TEXT("%s does not compile:%s"), *Blueprint.GetName(), *Said));
		}
	};
}

namespace
{
	/** What a file says, or nothing and why. */
	TSharedPtr<FJsonObject> Read(const FString& File, const FString& Root, FString& Problem)
	{
		FString Text;
		if (!FFileHelper::LoadFileToString(Text, *File)) { Problem = FString::Printf(TEXT("%s cannot be read"), *File); return nullptr; }
		Text.ReplaceInline(TEXT("{root}"), *Root, ESearchCase::CaseSensitive);
		TSharedPtr<FJsonObject> Out;
		if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Out) || !Out || !Out->HasTypedField<EJson::Array>(TEXT("assets")) || !Out->HasTypedField<EJson::String>(TEXT("folder")))
		{
			Problem = FString::Printf(TEXT("%s is no interface"), *File);
			return nullptr;
		}
		int32 Version = 0;
		if (Out->TryGetNumberField(TEXT("version"), Version) && Version == 1) return Out;
		Problem = FString::Printf(TEXT("%s has version %d; this plugin reads version 1"), *File, Version);
		return nullptr;
	}
}

FString UStudioInterface::Build(const FString& File, const FString& Folder, TArray<FString>& Assets)
{
	FString Root = Folder;
	Root.RemoveFromEnd(TEXT("/"));
	if (!FPackageName::IsValidLongPackageName(Root)) return FString::Printf(TEXT("%s is no folder of the project"), *Folder);
	FString Problem;
	const TSharedPtr<FJsonObject> Job = Read(File, Root, Problem);
	if (!Job) return Problem;
	FBuilder Builder(FPaths::GetPath(FPaths::ConvertRelativePathToFull(File)));
	for (const TSharedPtr<FJsonValue>& Row : Job->GetArrayField(TEXT("assets")))
	{
		Builder.Asset(*Row->AsObject());
		if (!Builder.Problem.IsEmpty()) return Builder.Problem;
	}
	Builder.Save();
	for (const TStrongObjectPtr<UObject>& One : Builder.Made) Assets.Add(One->GetPathName());
	return Builder.Problem;
}

TArray<FString> UStudioInterface::TakenNames()
{
	TArray<FString> Out;
	for (TFieldIterator<FProperty> It(UStudioScreen::StaticClass()); It; ++It) Out.Add(It->GetName());
	for (TFieldIterator<UFunction> It(UStudioScreen::StaticClass()); It; ++It) Out.Add(It->GetName());
	return Out;
}

UStudioInterfaceFactory::UStudioInterfaceFactory()
{
	SupportedClass = UWidgetBlueprint::StaticClass();
	Formats.Add(TEXT("studioui;AssetStudio interface"));
	bEditorImport = true;
	bCreateNew = false;
}

UObject* UStudioInterfaceFactory::FactoryCreateFile(UClass* Class, UObject* Parent, FName Name, EObjectFlags Flags, const FString& File, const TCHAR* Parms, FFeedbackContext* Warn, bool& bCancelled)
{
	TArray<FString> Assets;
	FString Problem;
	if (const TSharedPtr<FJsonObject> Job = Read(File, FString(), Problem))
	{
		Problem = UStudioInterface::Build(File, FPackageName::GetLongPackagePath(Parent->GetOutermost()->GetName()) / Job->GetStringField(TEXT("folder")), Assets);
	}
	if (!Problem.IsEmpty())
	{
		Warn->Logf(ELogVerbosity::Error, TEXT("%s: %s"), *FPaths::GetCleanFilename(File), *Problem);
		return nullptr;
	}
	return LoadObject<UObject>(nullptr, *Assets.Last());
}
