from engines.mlx_chatterbox_engine import MLXChatterboxGenerator as ChatterboxGenerator
from engines.mlx_qwen_engine import MLXQwenGenerator


DEFAULT_TEXTS = {
    "en": "There was once a hare who was friends with a tortoise. One day, he challenged the tortoise to a race. Seeing how slow the tortoise was going, the hare thought he'll win this easily. So he took a nap while the tortoise kept on going. When the hare woke up, he saw that the tortoise was already at the finish line. Much to his chagrin, the tortoise won the race while he was busy sleeping. This story teaches us that slow and steady wins the race. Never underestimate your opponents, and always stay focused on your goals.",
    "pl": "Dawno, dawno temu, w pewnym królestwie żył sobie młody książę. Był odważny i mądry, ale najbardziej lubił słuchać opowieści starych rycerzy o odległych krainach i nieznanych przygodach. Każdego wieczora zasiadał przy ognisku i wsłuchiwał się w ich fascynujące opowieści. Marzył o tym, by samemu wyruszyć na wyprawę i odkryć nieznane ziemie.",
    "de": "Es war einmal ein kleiner Prinz, der auf einem kleinen Planeten lebte. Der Prinz besaß drei wunderschöne Vulkane, von denen zwei erloschen waren und einer noch aktiv war. Jeden Tag putzte er seine Vulkane und jätete das Unkraut auf seinem kleinen Planeten. Er war sehr zufrieden mit seinem einfachen Leben.",
    "fr": "Il était une fois un petit prince qui vivait sur une petite planète. Il avait trois volcans, dont deux étaient endormis et un encore actif. Chaque jour, il nettoyait ses volcans et désherbait son petit planète. Il était très heureux avec sa vie simple et tranquille.",
    "es": "Había una vez un pequeño príncipe que vivía en un pequeño planeta. Tenía tres volcanes, dos extinguidos y uno activo. Cada día limpiaba sus volcanes y quitaba las malas hierbas de su pequeño planeta. Era muy feliz con su vida sencilla y pacífica.",
    "it": "C'era una volta un piccolo principe che viveva su un piccolo pianeta. Aveva tre vulcani, due spenti e uno ancora attivo. Ogni giorno puliva i suoi vulcani e diserbava il suo piccolo pianeta. Era molto felice con la sua vita semplice e tranquilla.",
    "pt": "Era uma vez um pequeno principe que vivia num pequeno planeta. Ele tinha três vulcões, dois adormecidos e um ainda ativo. Todos os dias ele limpava os seus vulcões e removia as ervas daninhas do seu pequeno planeta. Era muito feliz com a sua vida simples e tranquila.",
    "nl": "Er was eens een kleine prins die op een kleine planeet woonde. Hij had drie vulkanen, waarvan er twee waren uitgewerkt en er nog één actief was. Elke dag maakte hij zijn vulkanen schoon en wiedde het onkruid op zijn kleine planeet. Hij was zeer tevreden met zijn eenvoudige leven.",
    "ru": "Жил-был маленький принц, который жил на маленькой планете. У него было три вулкана, два из которых потухли, а один все еще действовал. Каждый день он чистил вулканы и пропалывал сорняки на своей маленькой планете. Он был очень доволен своей простой жизнью.",
    "zh": "从前有一个小王子住在一颗小行星上。他有三座火山，其中两座已经熄灭，一座仍然活跃。每天他都会清理火山并除掉小行星上的杂草。他对自己的简单生活非常满意。",
    "ja": "昔、小さな王子様いました、小さな惑星の上に。三つの火山があり，二つは消えて、一つはまだ活動していました。毎日、火山を掃除して、小さな惑星の草取りをします。彼はシンプルな生活に満足していました。",
    "ko": "옛날에 작은 왕자가 있었습니다, 작은 행성 위에서. 그는 세 개의 화산을 가지고 있었고, 그 중 두 개는 꺼졌고 하나는 아직 활동하고 있었습니다. 매일 그는 화산을 청소하고 작은 행성에서 잡초를 뽑았습니다. 그는 그의 단순한 생활에 만족했습니다.",
    "ar": "كان هناك مرة أمير صغير يعيش على كوكب صغير. كان لديه ثلاثة براكين، اثنان منهما خامدان وواحد لا يزال نشطاً. كل يوم كان ينظف براكينه ويقضي على الأعشاب الضارة في كوكبه الصغير. كان راضياً جداً عن حياته البسيطة.",
    "hi": "एक बार की बात है, एक छोटा राजकुमार था जो एक छोटे ग्रह पर रहता था। उसके तीन ज्वालामुखी थे, जिनमें से दो बुझ गए थे और एक अभी भी सक्रिय था। हर दिन वह अपने ज्वालामुखियों को साफ करता था और अपने छोटे ग्रह से खरपतवार निकालता था। वह अपने सादे जीवन से बहुत संतुष्ट था।",
    "tr": "Bir zamanlar küçük bir prens vardı, küçük bir gezegende yaşıyordu. Üç yanardağı vardı, ikisi sönmüş ve biri hâlâ aktifti. Her gün yanardağlarını temizler ve küçük gezegenindeki yabani otları temizlerdi. Sade hayatından çok memnundu.",
    "sv": "Det var en gång en liten prins som bodde på en liten planet. Han hade tre vulkaner, varav två hade slocknat och en fortfarande var aktiv. Varje dag rensade han sina vulkaner och ogräs på sin lilla planet. Han var mycket nöjd med sitt enkla liv.",
    "no": "Det var en gang en liten prins som bodde på en liten planet. Han hadde tre vulkaner, hvorav to var slukket og en fremdeles var aktiv. Hver dag rensket han vulkanene og ugresset på sin lille planet. Han var veldig fornøyd med sitt enkle liv.",
    "da": "Der var engang en lille prins, der boede på en lille planet. Han havde tre vulkaner, hvoraf to var slukket og en stadig var aktiv. Hver dag rensede han sine vulkaner og ukrudt på sin lille planet. Han var meget tilfreds med sit enkle liv.",
    "fi": "Olipa kerran pieni prinssi, joka asui pienellä planeetalla. Hänellä oli kolme tulivuorta, joista kaksi oli sammunut ja yksi oli vielä aktiivinen. Joka päivä hän puhdisti tulivuoransa ja kitki rikkaruohoja pieneltä planeetaltaan. Hän oli hyvin tyytyväinen yksinkertaiseen elämäänsä.",
    "el": "Μια φορά κι έναν καιρό, ένα μικρό πρίγκιπα ζούσε σε έναν μικρό πλανήτη. Είχε τρία ηφαίστεια, δύο από τα οποία είχαν σβήσει και ένα ήταν ακόμα ενεργό. Κάθε μέρα καθάριζε τα ηφαίστειά του και ξερίζωνε τα ζιζάνια από τον μικρό του πλανήτη. Ήταν πολύ ευχαριστημένος με την απλή του ζωή.",
    "he": "פעם אחת, נסיך קטן גר בכוכב קטן. היו לו שלוש הרי געש, שניים מהם כבויים ואחד עדיין פעיל. בכל יום הוא ניקה את הרי הגעש שלו ועישב את העשבים השוטים בכוכב הקטן שלו. הוא היה מרוצה מאוד מחייו הפשוטים.",
    "ms": "Dulu sekali, seorang putera kecil tinggal di planet yang kecil. Dia mempunyai tiga gunung berapi, dua daripadanya telah padam dan satu masih aktif. Setiap hari dia membersihkan gunung berapinya dan menyiangi rumpai di planet kecilnya. Dia sangat berpuas hati dengan hidupnya yang mudah.",
    "sw": "Hapo zamani, kuna mfalme mdogo alikuwa anakaa kwenye sayari ndogo. Alikuwa na volkeno vitatu, mbili kati yao zimezimika na moja bado inafanya kazi. Kila siku alikuwa anakuanga volkeno na kuondoa magugu kwenye sayari yake ndogo. Alikuwa anafurahi sana na maisha yake rahisi.",
}

MODEL_OPTIONS = [
    "Chatterbox MLX",
    "Chatterbox Turbo MLX",
    "Qwen3-TTS MLX",
]

MODEL_CONFIG = {
    "Chatterbox MLX": {
        "engine": "chatterbox_mlx",
        "backend": "mlx",
        "languages": True,
        "voice_ref": True,
    },
    "Chatterbox Turbo MLX": {
        "engine": "chatterbox_turbo_mlx",
        "backend": "mlx",
        "languages": False,
        "voice_ref": True,
    },
    "Qwen3-TTS MLX": {
        "engine": "qwen3_tts_mlx",
        "backend": "mlx",
        "languages": True,
        "voice_ref": True,
        "has_instruct": True,
    },
}

MODEL_LANGUAGES = {
    "Chatterbox MLX": ChatterboxGenerator.LANGUAGES,
    "Chatterbox Turbo MLX": [("English", "en")],
    "Qwen3-TTS MLX": MLXQwenGenerator.LANGUAGES,
}