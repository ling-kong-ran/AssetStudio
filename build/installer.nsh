; Installer texts for the welcome and finish pages, one LangString per language.
; The languages are the installerLanguages in build/electron-builder.cjs; keep both lists in step.
; zh-CN is the original wording; the others are plain translations of it.
!macro customHeader

  ; SIMPCHINESE
  LangString AS_WelcomeTitle ${LANG_SIMPCHINESE} "欢迎安装 AssetStudio"
  LangString AS_WelcomeText ${LANG_SIMPCHINESE} "即将安装 AI 驱动的游戏资产工作区 AssetStudio（支持 3D 模型、骨骼动作、分层写实/科幻特效及一键导入 Blender / Godot / Unity / UE5）。$\r$\n$\r$\n点击「下一步」可自定义安装目录。"
  LangString AS_FinishTitle ${LANG_SIMPCHINESE} "AssetStudio 安装完成"
  LangString AS_FinishText ${LANG_SIMPCHINESE} "AssetStudio 已成功安装到您的电脑！$\r$\n$\r$\n桌面与开始菜单已创建「AssetStudio」快捷方式。保持下方勾选并点击「完成」即可立即启动工作区。"
  LangString AS_RunText ${LANG_SIMPCHINESE} "立即启动 AssetStudio"

  ; TRADCHINESE
  LangString AS_WelcomeTitle ${LANG_TRADCHINESE} "歡迎安裝 AssetStudio"
  LangString AS_WelcomeText ${LANG_TRADCHINESE} "即將安裝 AI 驅動的遊戲資產工作區 AssetStudio（支援 3D 模型、骨骼動作、分層寫實／科幻特效，以及一鍵匯入 Blender / Godot / Unity / UE5）。$\r$\n$\r$\n按一下「下一步」可自訂安裝資料夾。"
  LangString AS_FinishTitle ${LANG_TRADCHINESE} "AssetStudio 安裝完成"
  LangString AS_FinishText ${LANG_TRADCHINESE} "AssetStudio 已成功安裝到您的電腦！$\r$\n$\r$\n桌面與開始功能表已建立「AssetStudio」捷徑。保持下方勾選並按一下「完成」即可立即啟動工作區。"
  LangString AS_RunText ${LANG_TRADCHINESE} "立即啟動 AssetStudio"

  ; ENGLISH
  LangString AS_WelcomeTitle ${LANG_ENGLISH} "Welcome to the AssetStudio installer"
  LangString AS_WelcomeText ${LANG_ENGLISH} "This installs AssetStudio, an AI game asset workspace for 3D models, skeletal motion, layered realistic and sci-fi VFX, and one-click import into Blender, Godot, Unity and UE5.$\r$\n$\r$\nClick Next to choose the installation folder."
  LangString AS_FinishTitle ${LANG_ENGLISH} "AssetStudio is installed"
  LangString AS_FinishText ${LANG_ENGLISH} "AssetStudio was installed on your computer.$\r$\n$\r$\nShortcuts named AssetStudio were created on the desktop and in the Start menu. Leave the box below checked and click Finish to start the workspace now."
  LangString AS_RunText ${LANG_ENGLISH} "Start AssetStudio now"

  ; JAPANESE
  LangString AS_WelcomeTitle ${LANG_JAPANESE} "AssetStudio へようこそ"
  LangString AS_WelcomeText ${LANG_JAPANESE} "AI を活用したゲームアセット用ワークスペース AssetStudio をインストールします（3D モデル、スケルタルモーション、レイヤー式のリアル／SF エフェクト、Blender / Godot / Unity / UE5 へのワンクリック取り込みに対応）。$\r$\n$\r$\n[次へ] をクリックするとインストール先を選べます。"
  LangString AS_FinishTitle ${LANG_JAPANESE} "AssetStudio のインストールが完了しました"
  LangString AS_FinishText ${LANG_JAPANESE} "AssetStudio をコンピューターにインストールしました。$\r$\n$\r$\nデスクトップとスタートメニューに「AssetStudio」のショートカットを作成しました。下のチェックを入れたまま [完了] をクリックすると、ワークスペースをすぐに起動します。"
  LangString AS_RunText ${LANG_JAPANESE} "今すぐ AssetStudio を起動"

  ; KOREAN
  LangString AS_WelcomeTitle ${LANG_KOREAN} "AssetStudio 설치를 시작합니다"
  LangString AS_WelcomeText ${LANG_KOREAN} "AssetStudio는 3D 모델, 스켈레톤 모션, 레이어형 사실적·SF 이펙트, Blender / Godot / Unity / UE5로의 원클릭 가져오기를 지원하는 AI 기반 게임 에셋 작업 공간입니다.$\r$\n$\r$\n[다음]을 클릭하면 설치 폴더를 선택할 수 있습니다."
  LangString AS_FinishTitle ${LANG_KOREAN} "AssetStudio 설치가 완료되었습니다"
  LangString AS_FinishText ${LANG_KOREAN} "AssetStudio가 컴퓨터에 설치되었습니다.$\r$\n$\r$\n바탕 화면과 시작 메뉴에 AssetStudio 바로 가기가 만들어졌습니다. 아래 확인란을 선택한 채 [마침]을 클릭하면 작업 공간이 바로 실행됩니다."
  LangString AS_RunText ${LANG_KOREAN} "지금 AssetStudio 실행"

  ; GERMAN
  LangString AS_WelcomeTitle ${LANG_GERMAN} "Willkommen bei der Installation von AssetStudio"
  LangString AS_WelcomeText ${LANG_GERMAN} "AssetStudio ist ein KI-gestützter Arbeitsbereich für Spiel-Assets: 3D-Modelle, Skelettanimationen, mehrschichtige realistische und Sci-Fi-Effekte sowie Import in Blender, Godot, Unity und UE5 mit einem Klick.$\r$\n$\r$\nKlicken Sie auf „Weiter“, um den Installationsordner zu wählen."
  LangString AS_FinishTitle ${LANG_GERMAN} "AssetStudio ist installiert"
  LangString AS_FinishText ${LANG_GERMAN} "AssetStudio wurde auf Ihrem Computer installiert.$\r$\n$\r$\nVerknüpfungen namens AssetStudio wurden auf dem Desktop und im Startmenü angelegt. Lassen Sie das Kästchen unten aktiviert und klicken Sie auf „Fertigstellen“, um den Arbeitsbereich jetzt zu starten."
  LangString AS_RunText ${LANG_GERMAN} "AssetStudio jetzt starten"

  ; FRENCH
  LangString AS_WelcomeTitle ${LANG_FRENCH} "Bienvenue dans l'installation d'AssetStudio"
  LangString AS_WelcomeText ${LANG_FRENCH} "AssetStudio est un espace de travail de ressources de jeu assisté par IA : modèles 3D, mouvements squelettiques, effets visuels réalistes et science-fiction en couches, et import en un clic dans Blender, Godot, Unity et UE5.$\r$\n$\r$\nCliquez sur « Suivant » pour choisir le dossier d'installation."
  LangString AS_FinishTitle ${LANG_FRENCH} "AssetStudio est installé"
  LangString AS_FinishText ${LANG_FRENCH} "AssetStudio a été installé sur votre ordinateur.$\r$\n$\r$\nDes raccourcis AssetStudio ont été créés sur le bureau et dans le menu Démarrer. Laissez la case ci-dessous cochée et cliquez sur « Terminer » pour lancer l'espace de travail maintenant."
  LangString AS_RunText ${LANG_FRENCH} "Lancer AssetStudio maintenant"

  ; SPANISHINTERNATIONAL
  LangString AS_WelcomeTitle ${LANG_SPANISHINTERNATIONAL} "Bienvenido a la instalación de AssetStudio"
  LangString AS_WelcomeText ${LANG_SPANISHINTERNATIONAL} "AssetStudio es un espacio de trabajo con IA para recursos de juegos: modelos 3D, animación de esqueletos, efectos visuales realistas y de ciencia ficción por capas, e importación con un clic en Blender, Godot, Unity y UE5.$\r$\n$\r$\nHaga clic en «Siguiente» para elegir la carpeta de instalación."
  LangString AS_FinishTitle ${LANG_SPANISHINTERNATIONAL} "AssetStudio está instalado"
  LangString AS_FinishText ${LANG_SPANISHINTERNATIONAL} "AssetStudio se ha instalado en su equipo.$\r$\n$\r$\nSe han creado accesos directos de AssetStudio en el escritorio y en el menú Inicio. Deje marcada la casilla de abajo y haga clic en «Finalizar» para iniciar el espacio de trabajo ahora."
  LangString AS_RunText ${LANG_SPANISHINTERNATIONAL} "Iniciar AssetStudio ahora"

  ; PORTUGUESEBR
  LangString AS_WelcomeTitle ${LANG_PORTUGUESEBR} "Bem-vindo à instalação do AssetStudio"
  LangString AS_WelcomeText ${LANG_PORTUGUESEBR} "O AssetStudio é um espaço de trabalho com IA para recursos de jogos: modelos 3D, movimentos de esqueleto, efeitos visuais realistas e de ficção científica em camadas e importação com um clique para Blender, Godot, Unity e UE5.$\r$\n$\r$\nClique em “Avançar” para escolher a pasta de instalação."
  LangString AS_FinishTitle ${LANG_PORTUGUESEBR} "O AssetStudio foi instalado"
  LangString AS_FinishText ${LANG_PORTUGUESEBR} "O AssetStudio foi instalado no seu computador.$\r$\n$\r$\nAtalhos do AssetStudio foram criados na área de trabalho e no menu Iniciar. Deixe a caixa abaixo marcada e clique em “Concluir” para iniciar o espaço de trabalho agora."
  LangString AS_RunText ${LANG_PORTUGUESEBR} "Iniciar o AssetStudio agora"

  ; RUSSIAN
  LangString AS_WelcomeTitle ${LANG_RUSSIAN} "Установка AssetStudio"
  LangString AS_WelcomeText ${LANG_RUSSIAN} "AssetStudio — рабочая среда с ИИ для игровых ассетов: 3D-модели, скелетная анимация, многослойные реалистичные и sci-fi эффекты, импорт в Blender, Godot, Unity и UE5 одним щелчком.$\r$\n$\r$\nНажмите «Далее», чтобы выбрать папку установки."
  LangString AS_FinishTitle ${LANG_RUSSIAN} "AssetStudio установлен"
  LangString AS_FinishText ${LANG_RUSSIAN} "AssetStudio установлен на ваш компьютер.$\r$\n$\r$\nЯрлыки AssetStudio созданы на рабочем столе и в меню «Пуск». Оставьте флажок ниже включённым и нажмите «Готово», чтобы сразу запустить рабочую среду."
  LangString AS_RunText ${LANG_RUSSIAN} "Запустить AssetStudio сейчас"

  ; ITALIAN
  LangString AS_WelcomeTitle ${LANG_ITALIAN} "Benvenuto nell'installazione di AssetStudio"
  LangString AS_WelcomeText ${LANG_ITALIAN} "AssetStudio è uno spazio di lavoro con IA per risorse di gioco: modelli 3D, animazioni scheletriche, effetti visivi realistici e fantascientifici a livelli e importazione con un clic in Blender, Godot, Unity e UE5.$\r$\n$\r$\nFai clic su «Avanti» per scegliere la cartella di installazione."
  LangString AS_FinishTitle ${LANG_ITALIAN} "AssetStudio è stato installato"
  LangString AS_FinishText ${LANG_ITALIAN} "AssetStudio è stato installato sul computer.$\r$\n$\r$\nI collegamenti AssetStudio sono stati creati sul desktop e nel menu Start. Lascia selezionata la casella qui sotto e fai clic su «Fine» per avviare subito lo spazio di lavoro."
  LangString AS_RunText ${LANG_ITALIAN} "Avvia AssetStudio ora"

  ; TURKISH
  LangString AS_WelcomeTitle ${LANG_TURKISH} "AssetStudio kurulumuna hoş geldiniz"
  LangString AS_WelcomeText ${LANG_TURKISH} "AssetStudio; 3B modeller, iskelet hareketleri, katmanlı gerçekçi ve bilim kurgu efektleri ile Blender, Godot, Unity ve UE5'e tek tıkla aktarım sunan, yapay zekâ destekli bir oyun varlığı çalışma alanıdır.$\r$\n$\r$\nKurulum klasörünü seçmek için “İleri”ye tıklayın."
  LangString AS_FinishTitle ${LANG_TURKISH} "AssetStudio kuruldu"
  LangString AS_FinishText ${LANG_TURKISH} "AssetStudio bilgisayarınıza kuruldu.$\r$\n$\r$\nMasaüstünde ve Başlat menüsünde AssetStudio kısayolları oluşturuldu. Aşağıdaki kutuyu işaretli bırakıp “Son”a tıklayarak çalışma alanını hemen başlatabilirsiniz."
  LangString AS_RunText ${LANG_TURKISH} "AssetStudio'yu şimdi başlat"

  ; POLISH
  LangString AS_WelcomeTitle ${LANG_POLISH} "Witamy w instalatorze AssetStudio"
  LangString AS_WelcomeText ${LANG_POLISH} "AssetStudio to wspierane przez AI środowisko pracy z zasobami do gier: modele 3D, animacje szkieletowe, warstwowe realistyczne i science fiction efekty wizualne oraz import jednym kliknięciem do programów Blender, Godot, Unity i UE5.$\r$\n$\r$\nKliknij „Dalej”, aby wybrać folder instalacji."
  LangString AS_FinishTitle ${LANG_POLISH} "Zainstalowano AssetStudio"
  LangString AS_FinishText ${LANG_POLISH} "AssetStudio został zainstalowany na tym komputerze.$\r$\n$\r$\nSkróty AssetStudio zostały utworzone na pulpicie i w menu Start. Pozostaw zaznaczone pole poniżej i kliknij „Zakończ”, aby od razu uruchomić środowisko pracy."
  LangString AS_RunText ${LANG_POLISH} "Uruchom AssetStudio teraz"

  !define MUI_WELCOMEPAGE_TITLE "$(AS_WelcomeTitle)"
  !define MUI_WELCOMEPAGE_TEXT "$(AS_WelcomeText)"
  !define MUI_FINISHPAGE_TITLE "$(AS_FinishTitle)"
  !define MUI_FINISHPAGE_TEXT "$(AS_FinishText)"
  !define MUI_FINISHPAGE_RUN_TEXT "$(AS_RunText)"
!macroend
