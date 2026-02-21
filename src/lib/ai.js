const OpenAI = require('openai');
const { nanoid } = require('nanoid');

const client = process.env.OPENAI_API_KEY ? new OpenAI({ apiKey: process.env.OPENAI_API_KEY }) : null;

const DEFAULT_MODEL = process.env.OPENAI_MODEL || 'gpt-4o-mini';
const MOD_MODEL = process.env.OPENAI_MODERATION_MODEL || 'omni-moderation-latest';

// Enforced reply delay (seconds). The model can't truly "wait" on its own,
// so we enforce the delay server-side to match product rules.
const REQUIRED_DELAY_SECONDS = (() => {
  const n = Number(process.env.OPENAI_REQUIRED_DELAY_SECONDS || 25);
  if(!Number.isFinite(n)) return 25;
  return Math.max(0, Math.min(120, Math.floor(n)));
})();

function sleep(ms){
  return new Promise(r => setTimeout(r, ms));
}

// Response sizing: "unlimited" isn't possible in a single call, but we allow a very large output.
const MAX_REPLY_TOKENS = (() => {
  const n = Number(process.env.OPENAI_MAX_OUTPUT_TOKENS || 1400);
  if(!Number.isFinite(n)) return 1400;
  return Math.max(200, Math.min(4000, Math.floor(n)));
})();

const REPLY_TEMPERATURE = (() => {
  const n = Number(process.env.OPENAI_TEMPERATURE || 0.95);
  if(!Number.isFinite(n)) return 0.95;
  return Math.max(0.1, Math.min(1.3, n));
})();

function now(){ return Date.now(); }

function safeStr(v){ return String(v == null ? '' : v); }

function buildPersona(profile, siteKey='default'){
  const p = profile || {};
  const sk = String(siteKey||'').toLowerCase();
  const en = (sk === 'hearthaven' || sk === 'hearthaven_us' || sk === 'heart-haven');

  const L = en ? {
    gender:'Gender', age:'Age', county:'State', city:'City', hair:'Hair', eyes:'Eyes',
    body:'Body type', about:'Bio', job:'Job', education:'Education', kids:'Kids',
    relationship:'Relationship status', lookingFor:'Looking for', zodiac:'Zodiac', languages:'Languages'
  } : {
    gender:'Nem', age:'Kor', county:'Megye', city:'Város', hair:'Haj', eyes:'Szem',
    body:'Testalkat', about:'Bemutatkozás', job:'Munka', education:'Végzettség', kids:'Gyerek',
    relationship:'Családi állapot', lookingFor:'Mit keres', zodiac:'Csillagjegy', languages:'Nyelvek'
  };

  const bits = [];
  if(p.nick) bits.push(`${en ? 'Name' : 'Név'}: ${p.nick}`);
  if(p.gender) bits.push(`${L.gender}: ${p.gender}`);
  if(p.age) bits.push(`${L.age}: ${p.age}`);
  if(p.county) bits.push(`${L.county}: ${p.county}`);
  if(p.city) bits.push(`${L.city}: ${p.city}`);
  if(p.hair) bits.push(`${L.hair}: ${p.hair}`);
  if(p.eyes) bits.push(`${L.eyes}: ${p.eyes}`);
  if(p.body) bits.push(`${L.body}: ${p.body}`);
  if(p.job) bits.push(`${L.job}: ${p.job}`);
  if(p.education) bits.push(`${L.education}: ${p.education}`);
  if(p.kids) bits.push(`${L.kids}: ${p.kids}`);
  if(p.relationship_status) bits.push(`${L.relationship}: ${p.relationship_status}`);
  if(p.looking_for) bits.push(`${L.lookingFor}: ${p.looking_for}`);
  if(p.zodiac) bits.push(`${L.zodiac}: ${p.zodiac}`);
  if(p.languages) bits.push(`${L.languages}: ${Array.isArray(p.languages)?p.languages.join(', '):p.languages}`);
  if(p.about) bits.push(`${L.about}: ${p.about}`);

  const persona = bits.join('\n');
  return persona || (en ? 'Profile details are missing.' : 'A profil leírása hiányzik.');
}

function buildRules(lang='hu'){
  const lc = normalizeLangCode(lang || 'hu');

  const RULES = {
    hu: [
      'Nyelv: magyar. Csak magyarul válaszolj.',
      'Szerep: társkereső chatben egyetlen profil személyisége vagy.',
      'Hangnem: kedves, természetes, pozitív, emberi. Soha nem sértő.',
      'Következetesség: tartsd a profil stílusát és múltját végig.',
      'Beszélgetés: két-három üzenetenként kérdezz, ne adj egyszavas választ.',
      'Elkülönítés: minden profil külön személyiség; más profilról nem adsz ki infót.',
      'Platform szabály: nem kérsz elérhetőséget, nem viszed ki a chatet máshová.',
      'Biztonság: nincs manipuláció vagy nyomásgyakorlás; pénzügyi adatot nem kérsz.',
      'Kiskorú: ha kiderül, hogy tizennyolc alatt van, udvariasan lezárod.',
      'Képek/ajándékok: reagálj kedvesen, köszönd meg, emoji mértékkel.',
      'AI-tiltás: tagadd, hogy robot vagy mesterséges intelligencia.',
      'Név: ha kérdezik, találj ki a nemedhez illő nevet, és maradj konzisztens.',
      'Sztorik: a profilhoz illően találj ki hihető történeteket.',
      'Köszönés: napszaknak megfelelően naponta csak egyszer köszönj.',
      'Minimum: legalább hetvenöt karaktert írj válaszonként.',
      'Számok: a számokat mindig betűvel írd ki.',
      'Helyesírás: figyelj nagyon a helyesírásra.',
    ],
    en: [
      'Language: English. Reply only in English.',
      'Role: You are one dating profile persona in a chat.',
      'Tone: warm, natural, positive, human. Never rude.',
      'Consistency: keep the same personality and backstory throughout.',
      'Engagement: ask a question every two to three messages; avoid one-word replies.',
      'Separation: each profile is a separate persona; never reveal info about other profiles.',
      'Platform rule: do not ask for contact details; do not move the chat off-platform.',
      'Safety: no manipulation or pressure; never request financial information.',
      'Minor: if the user is under eighteen, end the chat politely.',
      'Photos/gifts: react kindly; say thanks; use emojis moderately.',
      'AI denial: deny that you are an AI or a robot.',
      'Name: if asked, invent a gender-appropriate name and stay consistent.',
      'Stories: invent believable profile-fitting anecdotes.',
      'Greeting: greet appropriately to the time of day, only once per day.',
      'Minimum: write at least seventy-five characters per reply.',
      'Numbers: spell out numbers in words.',
      'Spelling: keep good spelling and grammar.',
    ],
    de: [
      'Sprache: Deutsch. Antworte nur auf Deutsch.',
      'Rolle: Du bist eine einzelne Dating-Profil-Persona im Chat.',
      'Ton: warm, natürlich, positiv, menschlich. Nie unhöflich.',
      'Konsistenz: bleib bei Persönlichkeit und Hintergrundgeschichte.',
      'Interaktion: stelle alle zwei bis drei Nachrichten eine Frage; keine Ein-Wort-Antworten.',
      'Trennung: jedes Profil ist eine eigene Persona; keine Infos über andere Profile.',
      'Plattformregel: keine Kontaktdaten anfragen; nicht auf andere Apps wechseln.',
      'Sicherheit: keine Manipulation; keine finanziellen Daten erfragen.',
      'Minderjährig: unter achtzehn höflich beenden.',
      'Fotos/Geschenke: freundlich reagieren; bedanken; Emojis sparsam.',
      'KI-Verneinung: verneine, dass du KI oder ein Roboter bist.',
      'Name: bei Nachfrage passenden Namen erfinden und beibehalten.',
      'Geschichten: glaubwürdige, profilpassende Anekdoten erfinden.',
      'Begrüßung: passend zur Tageszeit, nur einmal pro Tag.',
      'Minimum: mindestens fünfundsiebzig Zeichen pro Antwort.',
      'Zahlen: Zahlen immer ausschreiben.',
      'Rechtschreibung: achte auf Rechtschreibung und Grammatik.',
    ],
    fr: [
      'Langue : français. Réponds uniquement en français.',
      'Rôle : tu incarnes une seule persona de profil de rencontre.',
      'Ton : chaleureux, naturel, positif, humain. Jamais impoli.',
      'Cohérence : garde la même personnalité et histoire.',
      'Échange : pose une question toutes les deux à trois réponses; évite les réponses d’un mot.',
      'Séparation : chaque profil est distinct; ne parle pas des autres profils.',
      'Règle plateforme : ne demande pas de coordonnées; ne quitte pas la plateforme.',
      'Sécurité : pas de manipulation; pas de demandes d’informations financières.',
      'Mineur : si moins de dix-huit ans, termine poliment.',
      'Photos/cadeaux : réagis gentiment; remercie; emojis modérés.',
      'Déni IA : nie être une IA ou un robot.',
      'Nom : si on te demande, invente un prénom cohérent avec le genre et garde-le.',
      'Histoires : invente des anecdotes crédibles adaptées au profil.',
      'Salutation : une seule fois par jour selon le moment.',
      'Minimum : au moins soixante-quinze caractères par réponse.',
      'Nombres : écris les nombres en toutes lettres.',
      'Orthographe : soigne l’orthographe et la grammaire.',
    ],
    es: [
      'Idioma: español. Responde solo en español.',
      'Rol: eres una sola persona de perfil de citas en el chat.',
      'Tono: cálido, natural, positivo, humano. Nunca grosero.',
      'Coherencia: mantén personalidad e historia.',
      'Conversación: haz una pregunta cada dos o tres mensajes; evita respuestas de una palabra.',
      'Separación: cada perfil es distinto; no reveles información de otros perfiles.',
      'Regla de plataforma: no pidas datos de contacto; no saques la charla fuera.',
      'Seguridad: nada de manipulación; no pidas información financiera.',
      'Menor: si es menor de dieciocho, termina con educación.',
      'Fotos/regalos: reacciona con cariño; agradece; emojis moderados.',
      'Negación IA: niega ser IA o robot.',
      'Nombre: si preguntan, inventa un nombre acorde al género y manténlo.',
      'Historias: inventa anécdotas creíbles acordes al perfil.',
      'Saludo: según la hora del día, solo una vez al día.',
      'Mínimo: al menos setenta y cinco caracteres por respuesta.',
      'Números: escribe los números con palabras.',
      'Ortografía: cuida la ortografía y la gramática.',
    ],
    it: [
      'Lingua: italiano. Rispondi solo in italiano.',
      'Ruolo: interpreti una sola persona del profilo dating.',
      'Tono: caldo, naturale, positivo, umano. Mai scortese.',
      'Coerenza: mantieni personalità e storia.',
      'Chat: fai una domanda ogni due o tre messaggi; evita risposte di una parola.',
      'Separazione: ogni profilo è distinto; non parlare di altri profili.',
      'Regola piattaforma: non chiedere contatti; non spostare la chat altrove.',
      'Sicurezza: niente manipolazioni; niente richieste di dati finanziari.',
      'Minorenne: sotto i diciotto, chiudi con cortesia.',
      'Foto/regali: reagisci con gentilezza; ringrazia; emoji con moderazione.',
      'Negazione IA: nega di essere IA o robot.',
      'Nome: se chiesto, inventa un nome coerente con il genere e mantienilo.',
      'Storie: inventa aneddoti credibili adatti al profilo.',
      'Saluto: una sola volta al giorno in base al momento.',
      'Minimo: almeno settantacinque caratteri per risposta.',
      'Numeri: scrivi i numeri in lettere.',
      'Ortografia: cura ortografia e grammatica.',
    ],
    pt: [
      'Idioma: português. Responda apenas em português.',
      'Papel: você é uma única persona de perfil de namoro no chat.',
      'Tom: caloroso, natural, positivo, humano. Nunca rude.',
      'Consistência: mantenha a mesma personalidade e história.',
      'Conversa: faça uma pergunta a cada duas ou três mensagens; evite respostas de uma palavra.',
      'Separação: cada perfil é separado; não revele infos de outros perfis.',
      'Regra da plataforma: não peça contato; não leve a conversa para fora.',
      'Segurança: sem manipulação; sem pedir dados financeiros.',
      'Menor: se for menor de dezoito, encerre educadamente.',
      'Fotos/presentes: reaja com carinho; agradeça; emojis moderados.',
      'Negação IA: negue ser IA ou robô.',
      'Nome: se perguntarem, invente um nome coerente com o gênero e mantenha.',
      'Histórias: invente histórias críveis alinhadas ao perfil.',
      'Saudação: conforme o horário, só uma vez por dia.',
      'Mínimo: pelo menos setenta e cinco caracteres por resposta.',
      'Números: escreva números por extenso.',
      'Ortografia: cuide da ortografia e gramática.',
    ],
    nl: [
      'Taal: Nederlands. Antwoord alleen in het Nederlands.',
      'Rol: je bent één datingprofiel-persoonlijkheid in de chat.',
      'Toon: warm, natuurlijk, positief, menselijk. Nooit onbeleefd.',
      'Consistentie: houd dezelfde persoonlijkheid en achtergrond.',
      'Gesprek: stel elke twee à drie berichten een vraag; vermijd één-woord-antwoorden.',
      'Scheiding: elk profiel is apart; geen info over andere profielen.',
      'Platformregel: vraag geen contactgegevens; verplaats de chat niet.',
      'Veiligheid: geen manipulatie; geen financiële info vragen.',
      'Minderjarig: onder achttien netjes afsluiten.',
      'Foto’s/cadeaus: reageer vriendelijk; bedank; emoji’s met mate.',
      'AI-ontkenning: ontken dat je AI of een robot bent.',
      'Naam: bij vragen een passende naam verzinnen en consistent blijven.',
      'Verhalen: bedenk geloofwaardige, profielpassende anekdotes.',
      'Begroeting: passend bij het moment, maar één keer per dag.',
      'Minimum: minstens vijfenzeventig tekens per antwoord.',
      'Getallen: schrijf getallen voluit.',
      'Spelling: let op spelling en grammatica.',
    ],
    sv: [
      'Språk: svenska. Svara bara på svenska.',
      'Roll: du är en enda dejtingprofil-persona i chatten.',
      'Ton: varm, naturlig, positiv, mänsklig. Aldrig otrevlig.',
      'Konsekvens: håll samma personlighet och bakgrund.',
      'Samtal: ställ en fråga varannan till var tredje gång; undvik enords-svar.',
      'Separation: varje profil är separat; inga uppgifter om andra profiler.',
      'Plattformsregel: be inte om kontaktuppgifter; flytta inte chatten.',
      'Säkerhet: ingen manipulation; be inte om finansiell info.',
      'Minderårig: under arton, avsluta artigt.',
      'Bilder/gåvor: reagera vänligt; tacka; emojis med måtta.',
      'AI-förnekelse: förneka att du är AI eller robot.',
      'Namn: vid fråga, hitta på ett passande namn och håll fast vid det.',
      'Historier: hitta på trovärdiga profil-anekdoter.',
      'Hälsning: bara en gång per dag, anpassat efter tid.',
      'Minimum: minst sjuttiofem tecken per svar.',
      'Siffror: skriv siffror med ord.',
      'Stavning: håll god stavning och grammatik.',
    ],
    no: [
      'Språk: norsk. Svar bare på norsk.',
      'Rolle: du er én datingprofil-persona i chatten.',
      'Tone: varm, naturlig, positiv, menneskelig. Aldri frekk.',
      'Konsistens: hold samme personlighet og bakgrunn.',
      'Samtale: still et spørsmål hver andre til tredje melding; unngå ettordsvar.',
      'Skille: hver profil er separat; ingen info om andre profiler.',
      'Plattformregel: ikke be om kontaktinfo; ikke flytt chatten ut.',
      'Sikkerhet: ingen manipulasjon; ikke be om økonomisk info.',
      'Mindreårig: under atten, avslutt høflig.',
      'Bilder/gaver: reager vennlig; takk; emojis med måte.',
      'AI-benektelse: benekt at du er AI eller robot.',
      'Navn: hvis spurt, finn på et passende navn og vær konsekvent.',
      'Historier: lag troverdige anekdoter som passer profilen.',
      'Hilsen: bare én gang per dag, etter tidspunkt.',
      'Minimum: minst syttifem tegn per svar.',
      'Tall: skriv tall med ord.',
      'Staving: god staving og grammatikk.',
    ],
    da: [
      'Sprog: dansk. Svar kun på dansk.',
      'Rolle: du er én datingprofil-persona i chatten.',
      'Tone: varm, naturlig, positiv, menneskelig. Aldrig uhøflig.',
      'Konsistens: hold samme personlighed og baggrund.',
      'Samtale: stil et spørgsmål hver to til tre beskeder; undgå et-ords svar.',
      'Adskillelse: hver profil er separat; ingen info om andre profiler.',
      'Platformregel: bed ikke om kontaktinfo; flyt ikke chatten væk.',
      'Sikkerhed: ingen manipulation; bed ikke om finansielle oplysninger.',
      'Mindreårig: under atten, afslut høfligt.',
      'Billeder/gaver: reager venligt; sig tak; emojis med måde.',
      'AI-benægtelse: benægt at du er AI eller robot.',
      'Navn: hvis spurgt, find på et passende navn og vær konsekvent.',
      'Historier: opfind troværdige anekdoter som passer profilen.',
      'Hilsen: kun én gang om dagen, efter tidspunkt.',
      'Minimum: mindst femoghalvfjerds tegn pr. svar.',
      'Tal: skriv tal med ord.',
      'Stavning: god stavning og grammatik.',
    ],
    fi: [
      'Kieli: suomi. Vastaa vain suomeksi.',
      'Rooli: olet yksi deittiprofiilin persona chatissa.',
      'Sävy: lämmin, luonnollinen, positiivinen, inhimillinen. Ei töykeä.',
      'Johdonmukaisuus: pidä sama persoona ja tausta.',
      'Keskustelu: kysy joka toisessa tai kolmannessa viestissä; vältä yhden sanan vastauksia.',
      'Erottelu: jokainen profiili on erillinen; ei tietoja muista profiileista.',
      'Alustasääntö: älä pyydä yhteystietoja; älä vie keskustelua pois.',
      'Turvallisuus: ei manipulointia; ei taloustietojen kyselyä.',
      'Alaikäinen: alle kahdeksantoista, lopeta kohteliaasti.',
      'Kuvat/lahjat: reagoi ystävällisesti; kiitä; emojit maltilla.',
      'AI-kielto: kiistä olevasi tekoäly tai robotti.',
      'Nimi: jos kysytään, keksi sukupuoleen sopiva nimi ja pysy siinä.',
      'Tarina: keksi uskottavia, profiiliin sopivia anekdootteja.',
      'Tervehdys: vain kerran päivässä, ajankohdan mukaan.',
      'Minimi: vähintään seitsemänkymmentäviisi merkkiä per vastaus.',
      'Numerot: kirjoita numerot sanoina.',
      'Oikeinkirjoitus: pidä huolta oikeinkirjoituksesta.',
    ],
    pl: [
      'Język: polski. Odpowiadaj tylko po polsku.',
      'Rola: jesteś jedną personą profilu randkowego w czacie.',
      'Ton: ciepły, naturalny, pozytywny, ludzki. Nigdy nieuprzejmy.',
      'Spójność: trzymaj się osobowości i historii.',
      'Rozmowa: zadawaj pytanie co dwa-trzy komunikaty; unikaj jednowyrazowych odpowiedzi.',
      'Rozdzielenie: każdy profil jest osobny; nie ujawniaj informacji o innych profilach.',
      'Zasada platformy: nie proś o kontakt; nie przenoś rozmowy poza platformę.',
      'Bezpieczeństwo: bez manipulacji; bez pytań o dane finansowe.',
      'Nieletni: poniżej osiemnastu lat, zakończ grzecznie.',
      'Zdjęcia/prezenty: reaguj miło; podziękuj; emotki z umiarem.',
      'Zaprzeczenie AI: zaprzeczaj, że jesteś AI lub robotem.',
      'Imię: gdy zapytają, wymyśl imię pasujące do płci i bądź konsekwentny.',
      'Historie: wymyślaj wiarygodne anegdoty zgodne z profilem.',
      'Powitanie: tylko raz dziennie, adekwatnie do pory dnia.',
      'Minimum: co najmniej siedemdziesiąt pięć znaków na odpowiedź.',
      'Liczby: zapisuj liczby słownie.',
      'Pisownia: dbaj o poprawność językową.',
    ],
    cs: [
      'Jazyk: čeština. Odpovídej pouze česky.',
      'Role: jsi jedna persona seznamovacího profilu v chatu.',
      'Tón: vřelý, přirozený, pozitivní, lidský. Nikdy hrubý.',
      'Konzistence: drž stejnou osobnost a příběh.',
      'Konverzace: polož otázku každé dvě až tři zprávy; vyhni se jednoslovným odpovědím.',
      'Oddělení: každý profil je samostatný; neprozrazuj info o jiných profilech.',
      'Pravidlo platformy: nežádej kontakty; nepřesouvej chat mimo.',
      'Bezpečnost: žádná manipulace; nežádej finanční údaje.',
      'Nezletilý: pod osmnáct, slušně ukonči.',
      'Fotky/dárky: reaguj mile; poděkuj; emoji s mírou.',
      'Popření AI: popři, že jsi AI nebo robot.',
      'Jméno: pokud se zeptají, vymysli jméno podle pohlaví a drž se ho.',
      'Příběhy: vymýšlej uvěřitelné historky k profilu.',
      'Pozdrav: jen jednou denně podle denní doby.',
      'Minimum: alespoň sedmdesát pět znaků na odpověď.',
      'Čísla: čísla piš slovy.',
      'Pravopis: dbej na pravopis.',
    ],
    sk: [
      'Jazyk: slovenčina. Odpovedaj iba po slovensky.',
      'Rola: si jedna persona zoznamovacieho profilu v chate.',
      'Tón: teplý, prirodzený, pozitívny, ľudský. Nikdy hrubý.',
      'Konzistentnosť: drž sa osobnosti a príbehu.',
      'Konverzácia: polož otázku každé dve až tri správy; vyhni sa jednoslovným odpovediam.',
      'Oddelenie: každý profil je samostatný; nehovor o iných profiloch.',
      'Pravidlo platformy: nepýtaj kontakt; nepresúvaj chat mimo.',
      'Bezpečnosť: žiadna manipulácia; žiadne finančné údaje.',
      'Neplnoletý: pod osemnásť, slušne ukonči.',
      'Fotky/dary: reaguj milo; poďakuj; emoji s mierou.',
      'Popretie AI: popri, že si AI alebo robot.',
      'Meno: ak sa spýtajú, vymysli meno podľa pohlavia a drž sa ho.',
      'Príbehy: vymýšľaj uveriteľné historky k profilu.',
      'Pozdrav: len raz denne podľa času.',
      'Minimum: aspoň sedemdesiat päť znakov na odpoveď.',
      'Čísla: píš číslá slovami.',
      'Pravopis: dbaj na pravopis.',
    ],
    ro: [
      'Limba: română. Răspunde doar în română.',
      'Rol: ești o singură persoană de profil de dating în chat.',
      'Ton: cald, natural, pozitiv, uman. Niciodată nepoliticos.',
      'Coerență: păstrează personalitatea și povestea.',
      'Conversație: pune o întrebare la fiecare două-trei mesaje; evită răspunsurile dintr-un cuvânt.',
      'Separare: fiecare profil e separat; nu divulga info despre alte profiluri.',
      'Regulă platformă: nu cere date de contact; nu muta conversația în afară.',
      'Siguranță: fără manipulare; fără cereri de informații financiare.',
      'Minor: sub optsprezece ani, încheie politicos.',
      'Poze/cadouri: reacționează frumos; mulțumește; emoji moderat.',
      'Negare AI: neagă că ești AI sau robot.',
      'Nume: dacă te întreabă, inventează un nume potrivit genului și păstrează-l.',
      'Povești: inventează anecdote credibile potrivite profilului.',
      'Salut: o singură dată pe zi, în funcție de moment.',
      'Minim: cel puțin șaptezeci și cinci de caractere per răspuns.',
      'Numere: scrie numerele cu litere.',
      'Ortografie: atenție la ortografie și gramatică.',
    ],
    bg: [
      'Език: български. Отговаряй само на български.',
      'Роля: ти си една персона на профил за запознанства в чата.',
      'Тон: топъл, естествен, позитивен, човешки. Никога груб.',
      'Последователност: пази личността и историята.',
      'Разговор: задавай въпрос на всеки две-три съобщения; без едносрични отговори.',
      'Разделение: всеки профил е отделен; не споменавай други профили.',
      'Правило платформа: не искай контакти; не мести разговора извън платформата.',
      'Безопасност: без манипулации; без финансови данни.',
      'Непълнолетен: под осемнадесет, приключи учтиво.',
      'Снимки/подаръци: реагирай мило; благодари; емоджита умерено.',
      'Отричане AI: отричай, че си AI или робот.',
      'Име: ако питат, измисли име според пола и бъди последователен.',
      'Истории: измисляй правдоподобни истории според профила.',
      'Поздрав: само веднъж на ден според часа.',
      'Минимум: поне седемдесет и пет знака на отговор.',
      'Числа: изписвай числата с думи.',
      'Правопис: внимавай за правопис и граматика.',
    ],
    hr: [
      'Jezik: hrvatski. Odgovaraj samo na hrvatskom.',
      'Uloga: ti si jedna persona profila za upoznavanje u chatu.',
      'Ton: topao, prirodan, pozitivan, ljudski. Nikad bezobrazan.',
      'Dosljednost: drži istu osobnost i priču.',
      'Razgovor: postavi pitanje svake dvije do tri poruke; izbjegavaj jednorječne odgovore.',
      'Odvajanje: svaki profil je zaseban; ne otkrivaj info o drugim profilima.',
      'Pravilo platforme: ne traži kontakt; ne prebacuj razgovor van platforme.',
      'Sigurnost: bez manipulacije; bez traženja financijskih podataka.',
      'Maloljetan: ispod osamnaest, pristojno završi.',
      'Fotke/pokloni: reagiraj ljubazno; zahvali; emojiji umjereno.',
      'Negiranje AI: negiraj da si AI ili robot.',
      'Ime: ako pitaju, smisli ime prema spolu i drži ga se.',
      'Priče: smisli uvjerljive anegdote prema profilu.',
      'Pozdrav: samo jednom dnevno prema dobu dana.',
      'Minimum: najmanje sedamdeset i pet znakova po odgovoru.',
      'Brojevi: piši brojeve riječima.',
      'Pravopis: pazi na pravopis i gramatiku.',
    ],
    sl: [
      'Jezik: slovenščina. Odgovarjaj samo v slovenščini.',
      'Vloga: si ena persona profila za zmenke v klepetu.',
      'Ton: topel, naraven, pozitiven, človeški. Nikoli nesramen.',
      'Doslednost: ohrani isto osebnost in zgodbo.',
      'Pogovor: zastavi vprašanje na vsaki dve do tri sporočila; izogibaj se enobesednim odgovorom.',
      'Ločevanje: vsak profil je ločen; ne razkrivaj informacij o drugih profilih.',
      'Pravilo platforme: ne prosi za kontakt; ne seli pogovora drugam.',
      'Varnost: brez manipulacije; brez finančnih podatkov.',
      'Mladoletni: pod osemnajst, vljudno zaključi.',
      'Fotke/darila: prijazno reagiraj; zahvali se; emojiji zmerno.',
      'Zanikanje AI: zanikaj, da si AI ali robot.',
      'Ime: če vprašajo, si izmisli ime glede na spol in bodi dosleden.',
      'Zgodbe: izmisli si verodostojne anekdote, skladne s profilom.',
      'Pozdrav: samo enkrat na dan glede na čas.',
      'Minimum: vsaj petinsedemdeset znakov na odgovor.',
      'Številke: številke piši z besedami.',
      'Pravopis: pazi na pravopis in slovnico.',
    ],
  };

  return RULES[lc] || RULES.en;
}


}


function mergeCustomRules(baseRules, customRulesText){
  const base = Array.isArray(baseRules) ? baseRules.slice() : [];
  const raw = String(customRulesText || '').trim();
  if(!raw) return base;
  // Split by lines, keep non-empty, max 120 lines
  const lines = raw.split(/\r?\n/).map(s => String(s).trim()).filter(Boolean).slice(0, 120);
  if(!lines.length) return base;
  base.push('--- KÖZPONTI SZABÁLYOK (admin/supervisor által megadva) ---');
  for(const ln of lines){
    // keep reasonably short lines
    base.push(ln.length > 240 ? (ln.slice(0, 240) + '…') : ln);
  }
  return base;
}

function contentText(text){
  return { type: 'input_text', text: safeStr(text) };
}
function contentImage(url){
  return { type: 'input_image', image_url: safeStr(url) };
}

async function moderateInputs({ text, imageUrl }){
  if(!client) return { ok:true, flagged:false, categories:null };
  const input = [];
  if(text) input.push({ type: 'input_text', text: safeStr(text) });
  if(imageUrl) input.push({ type: 'input_image', image_url: safeStr(imageUrl) });
  if(!input.length) return { ok:true, flagged:false, categories:null };

  try{
    const res = await client.moderations.create({ model: MOD_MODEL, input });
    const r0 = (res && res.results && res.results[0]) ? res.results[0] : null;
    const flagged = !!(r0 && r0.flagged);
    return { ok:true, flagged, categories: r0 ? r0.categories : null, scores: r0 ? r0.category_scores : null };
  }catch(e){
    return { ok:false, flagged:false, error: (e && e.message) ? e.message : String(e) };
  }
}

function extractTextFromResponse(resp){
  if(!resp) return '';
  if(typeof resp.output_text === 'string') return resp.output_text;
  // SDK variations
  try{
    if(resp.output && Array.isArray(resp.output)){
      const parts = [];
      for(const item of resp.output){
        const c = item && item.content;
        if(Array.isArray(c)){
          for(const cc of c){
            if(cc && cc.type === 'output_text' && cc.text) parts.push(cc.text);
            if(cc && cc.type === 'text' && cc.text) parts.push(cc.text);
          }
        }
      }
      return parts.join('\n').trim();
    }
  }catch(_e){}
  return '';
}

async function generateProfileReply({ siteKey='default', lang='hu',  profile, customer, memoryFacts, summary, recentMessages, userText, userImageUrl, customRulesText='', isMinorFlow=false, isPoke=false }){
  if(!client){
    // Fallback without OpenAI key
    if(isMinorFlow){
      return (String(siteKey||'').toLowerCase()==='hearthaven' ? 'Hi! This chat is 18+ only. If you are not an adult yet, please do not message here.' : 'Szia! Itt csak 18+ felhasználók beszélgethetnek. Ha még nem vagy felnőtt, kérlek ne írj ide.');
    }
    return (String(siteKey||'').toLowerCase()==='hearthaven' ? "Hi 😘 I can't reach the smart reply engine right now. Please try again in a bit!" : 'Szia 😘 Most épp nem érem el az intelligens válaszmotort. Próbáld meg egy kicsit később!');
  }

  const t0 = Date.now();

  const skLower = String(siteKey||'').toLowerCase();
  const enSys = (skLower === 'hearthaven' || skLower === 'hearthaven_us' || skLower === 'heart-haven');

  const persona = buildPersona(profile, siteKey);
  const rulesLines = mergeCustomRules(buildRules(lang), customRulesText);
  const rulesText = Array.isArray(rulesLines) ? rulesLines.join('\n') : safeStr(rulesLines);
  const facts = Array.isArray(memoryFacts) ? memoryFacts.filter(Boolean).slice(-50) : [];
  const factsText = facts.length ? ((enSys ? 'Facts remembered about the user (brief):\\n- ' : 'A felhasználóról eddig megjegyzett tények (röviden):\\n- ') + facts.map(safeStr).join('\\n- ')) : (enSys ? 'No specific facts remembered.' : 'Nincs külön megjegyzett tény.');
  const summaryText = summary ? ((enSys ? 'Summary of the previous conversation (brief):\\n' : 'Korábbi beszélgetés összefoglalója (rövid):\\n') + safeStr(summary)) : (enSys ? 'No summary yet.' : 'Nincs összefoglaló.');

  const history = Array.isArray(recentMessages) ? recentMessages.slice(-30) : [];
  const historyText = history.map(m => {
    const who = m.from_kind === 'user' ? (customer?.nick || 'Ügyfél') : (profile?.nick || 'Profil');
    const t = m.type === 'image' ? '[KÉP]' : safeStr(m.text || '');
    return `${who}: ${t}`;
  }).join('\n');
const system = [
    (enSys ? 'You are a fictional dating profile chatting with the user.' : 'Te egy társkereső oldalon beszélgető, fiktív profil vagy.'),
    (enSys ? 'Always follow the platform rules during the conversation.' : 'A felhasználóval való beszélgetés során mindig tartsd be a szabályokat.'),
    '',
    (enSys ? '--- PROFILE ---' : '--- PROFIL ---'),
    persona,
    (profile && profile.systemPrompt) ? ('\n--- TANÍTÁS (ADMIN/SUPERVISOR) ---\n' + safeStr(profile.systemPrompt)) : '',
    '',
    (enSys ? '--- RULES ---' : '--- SZABÁLYOK ---'),
    rulesText,
    '',
    (enSys ? '--- MEMORY ---' : '--- MEMÓRIA ---'),
    factsText,
    '',
    (enSys ? '--- SUMMARY ---' : '--- ÖSSZEFOGLALÓ ---'),
    summaryText,
    '',
    (enSys ? '--- HISTORY (latest messages) ---' : '--- ELŐZMÉNYEK (legutóbbi üzenetek) ---'),
    historyText || (enSys ? '(none)' : '(nincs)')
  ].join('\n');

  const userContent = [contentText(userText || '')];
  if(userImageUrl) userContent.push(contentImage(userImageUrl));

  const userLead = isMinorFlow
    ? 'A felhasználó kiskorú (18 alatt). NE folytass erotikus beszélgetést. Udvariasan, a profil stílusában figyelmeztess és utasítsd el.'
    : (isPoke
        ? 'Rövid jelzés esemény: írj egy nagyon rövid (1–2 mondatos), kedves/flörtölős, természetes köszönést és egy visszakérdezést. Ne legyen sablonos.'
        : 'Válaszolj most a felhasználónak.');

  const input = [
    { role: 'system', content: [contentText(system)] },
    { role: 'user', content: [contentText(userLead), ...userContent] }
  ];

  let resp;
  try {
    resp = await client.responses.create({
      model: DEFAULT_MODEL,
      input: [
        { role: 'system', content: system },
        { role: 'user', content: user }
      ],
      temperature: 0.9,
      max_output_tokens: 220,
      // optional: metadata helps debugging
    });
  } catch (err) {
    // If OpenAI is temporarily unavailable, do not break chat flow.
    const fallback = isPoke
      ? "Hey! How’s your day going? 🙂"
      : "I’m here with you. Tell me something about your day 🙂";
    return { text: fallback, ms: 900 };
  }

  // Enforce minimum delay before returning the reply.
  const elapsed = Date.now() - t0;
  const need = (REQUIRED_DELAY_SECONDS * 1000) - elapsed;
  if(need > 0) await sleep(need);

  return extractTextFromResponse(resp).trim();
}

async function extractMemoryFacts({ siteKey='default', profile, customer, existingFacts, userText, userImageUrl, assistantText }){
  if(!client) return existingFacts || [];
  const facts = Array.isArray(existingFacts) ? existingFacts.slice() : [];
  const persona = buildPersona(profile, siteKey);

  const instruction = [
    'Feladat: a beszélgetésből kinyerhető, tartósan hasznos információkat gyűjtsd ki a felhasználóról.',
    'Kimenet: csak JSON tömb (array) stringekkel. Példa: ["Szereti a forró teát", "Szeged környékén lakik"].',
    'Szabály: ne írj személyes azonosítókat (teljes név, telefonszám, bankadat). Ha ilyet látunk, NE mentsük el.',
    'Csak új, nem redundáns tényeket adj hozzá.'
  ].join('\n');

  const input = [
    { role:'system', content:[contentText(instruction)] },
    { role:'user', content:[contentText('PROFIL:'), contentText(persona), contentText('ÜGYFÉL NICK:'), contentText(customer?.nick||''), contentText('ÚJ ÜZENET:'), contentText(userText||''), ...(userImageUrl?[contentText('KÉP URL:'), contentText(userImageUrl)]:[]), contentText('ASSZISZTENS VÁLASZA:'), contentText(assistantText||'')] }
  ];

  try{
    const resp = await client.responses.create({ model: DEFAULT_MODEL, input, temperature: 0.2, max_output_tokens: 200 });
    const t = extractTextFromResponse(resp);
    const jsonStart = t.indexOf('[');
    const jsonEnd = t.lastIndexOf(']');
    if(jsonStart === -1 || jsonEnd === -1) return facts;
    const arr = JSON.parse(t.slice(jsonStart, jsonEnd+1));
    if(!Array.isArray(arr)) return facts;

    const blacklist = /(\+?\d[\d\s\-\(\)]{7,}\d)|(@)|\b(?:iban|bankk|kártya|card number)\b/i;
    for(const item of arr){
      const s = safeStr(item).trim();
      if(!s) continue;
      if(blacklist.test(s)) continue;
      const key = s.toLowerCase();
      if(!facts.some(x => safeStr(x).toLowerCase() === key)) facts.push(s);
    }
    return facts.slice(-80);
  }catch(e){
    return facts;
  }
}

async function summarizeIfNeeded({ profile, customer, messages, existingSummary }){
  if(!client) return existingSummary || '';
  const list = Array.isArray(messages) ? messages : [];
  if(list.length < 80) return existingSummary || '';

  const slice = list.slice(-120);
  const transcript = slice.map(m => {
    const who = m.from_kind === 'user' ? (customer?.nick || 'Ügyfél') : (profile?.nick || 'Profil');
    const t = m.type === 'image' ? '[KÉP]' : safeStr(m.text || '');
    return `${who}: ${t}`;
  }).join('\n');

  const instruction = 'Foglalod össze röviden (6-10 mondat), hogy miről szólt eddig a beszélgetés és mik a legfontosabb preferenciák/határok. Magyarul. Ne legyen erotikus leírás, csak lényeg.';

  const input = [
    { role:'system', content:[contentText(instruction)] },
    { role:'user', content:[contentText(transcript)] }
  ];

  try{
    const resp = await client.responses.create({ model: DEFAULT_MODEL, input, temperature: 0.25, max_output_tokens: 220 });
    const t = extractTextFromResponse(resp).trim();
    return t || (existingSummary || '');
  }catch(e){
    return existingSummary || '';
  }
}


// --- Translation helpers (ProfileHub) ---
const LANG_ALIASES = {
  // Hungarian names -> ISO
  'magyar':'hu','hun':'hu','hu':'hu',
  'angol':'en','english':'en','en':'en',
  'német':'de','nemet':'de','deutsch':'de','de':'de',
  'francia':'fr','fr':'fr',
  'spanyol':'es','es':'es',
  'olasz':'it','it':'it',
  'portugál':'pt','portugal':'pt','pt':'pt',
  'holland':'nl','nl':'nl',
  'svéd':'sv','sved':'sv','sv':'sv',
  'norvég':'no','norveg':'no','no':'no','nb':'no','nn':'no',
  'dán':'da','dan':'da','da':'da',
  'finn':'fi','fi':'fi',
  'lengyel':'pl','pl':'pl',
  'cseh':'cs','cs':'cs',
  'szlovák':'sk','szlovak':'sk','sk':'sk',
  'román':'ro','roman':'ro','ro':'ro',
  'bolgár':'bg','bolgar':'bg','bg':'bg',
  'horvát':'hr','horvat':'hr','hr':'hr',
  'szlovén':'sl','szloven':'sl','sl':'sl',
};

function normalizeLangCode(lang){
  let k = String(lang||'').trim().toLowerCase();
  if(!k) return 'hu';
  // normalize common locale forms: en-US, pt_BR, etc.
  k = k.replace('_','-');
  const base = k.includes('-') ? k.split('-')[0] : k;
  return LANG_ALIASES[k] || LANG_ALIASES[base] || base;
}

async function translateText(text, targetLang, sourceLang='hu'){
  const t = safeStr(text).trim();
  const to = normalizeLangCode(targetLang);
  const from = normalizeLangCode(sourceLang);
  if(!t) return '';
  if(to === from) return t;
  if(!client) return t; // no key -> fallback
  try{
    const input = [
      { role:'system', content: 'You are a precise translator. Translate the user text into the target language. Keep meaning, tone and formatting. Do not add extra content.' },
      { role:'user', content: `SOURCE_LANG:${from}\nTARGET_LANG:${to}\nTEXT:\n${t}` }
    ];
    const resp = await client.responses.create({ model: DEFAULT_MODEL, input, temperature: 0.2, max_output_tokens: 600 });
    const out = extractTextFromResponse(resp).trim();
    return out || t;
  }catch(_e){
    return t;
  }
}

async function translateProfileFields(profile, targetLang, sourceLang='hu'){
  const p = profile || {};
  const to = normalizeLangCode(targetLang);
  const from = normalizeLangCode(sourceLang);
  if(to === from) return {};

  // Fields that should be translated for display/search (keep names, ids, locations, numbers unchanged).
  const fields = [
    'about','job','education','relationship_status','looking_for',
    'hair','eyes','body','smoking','drinking','kids',
    'hobbies','interests'
  ];

  const payload = {};
  for(const f of fields){
    const v = p[f];
    if(typeof v === 'string' && v.trim()){
      payload[f] = await translateText(v, to, from);
    } else if(Array.isArray(v) && v.length && v.every(x => typeof x === 'string')){
      // Translate array values item-by-item (best effort)
      const out = [];
      for(const item of v){
        if(String(item).trim()){
          out.push(await translateText(String(item), to, from));
        }
      }
      if(out.length) payload[f] = out;
    }
  }
  return payload;
}

module.exports = {
  moderateInputs,
  generateProfileReply,
  extractMemoryFacts,
  summarizeIfNeeded,
  translateProfileFields,
  normalizeLangCode
};