#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
using namespace juce;
using Coef = dsp::IIR::ArrayCoefficients<float>;

struct Knob { const char* id; const char* name; float lo, hi, def; int module; };
static const Knob knobs[] = {
 {"gThr","Threshold",-80,0,-45,0}, {"gRange","Range",0,40,18,0},
 {"pDrive","Drive",0,30,8,1}, {"pOut","Output",-18,18,0,1},
 {"cPeak","Peak Red.",0,100,30,2}, {"cGain","Gain",0,24,3,2},
 {"lBoost","Low Boost",0,10,0,3}, {"lCut","Low Atten",0,10,0,3},
 {"hBoost","High Boost",0,10,0,3}, {"hCut","High Atten",0,10,0,3},
 {"dThr","Threshold",-50,0,-28,4}, {"dAmt","Amount",0,100,50,4}, {"dFreq","Freq",2000,12000,6500,4},
 {"iAmt","Inflate",0,100,50,5}, {"iCurve","Curve",-50,50,0,5}};
static const char* moduleNames[] = {"Clean Audio","Preamp 73","Compressor 2A","EQ 1A","De-Esser","Power"};
static const float lowFreqs[] = {20,30,60,100}, highFreqs[] = {3000,4000,5000,8000,10000,12000,16000};

static AudioProcessorValueTreeState::ParameterLayout layout()
{
    AudioProcessorValueTreeState::ParameterLayout l;
    for (int i = 0; i < 6; ++i)
        l.add (std::make_unique<AudioParameterBool> (ParameterID {"on" + String (i), 1}, String (moduleNames[i]) + " On", true));
    for (auto& k : knobs)
        l.add (std::make_unique<AudioParameterFloat> (ParameterID {k.id, 1}, String (moduleNames[k.module]) + " " + k.name,
               NormalisableRange<float> (k.lo, k.hi, 0.1f), k.def));
    l.add (std::make_unique<AudioParameterChoice> (ParameterID {"lFreq",1}, "Low Freq", StringArray {"20 Hz","30 Hz","60 Hz","100 Hz"}, 2));
    l.add (std::make_unique<AudioParameterChoice> (ParameterID {"hFreq",1}, "High Freq", StringArray {"3k","4k","5k","8k","10k","12k","16k"}, 4));
    l.add (std::make_unique<AudioParameterBool> (ParameterID {"look",1}, "Lookahead", true));
    l.add (std::make_unique<AudioParameterBool> (ParameterID {"limit",1}, "Limit", false));
    l.add (std::make_unique<AudioParameterBool> (ParameterID {"split",1}, "Split", true));
    return l;
}

class Proc : public AudioProcessor
{
public:
    AudioProcessorValueTreeState state { *this, nullptr, "VOX", layout() };
    std::atomic<float> grGate {0}, grComp {0}, grDess {0}, preLevel {-60}, outL {-60}, outR {-60};

    Proc() : AudioProcessor (BusesProperties().withInput ("In", AudioChannelSet::stereo()).withOutput ("Out", AudioChannelSet::stereo())) {}
    float v (const String& id) const { return state.getRawParameterValue (id)->load(); }

    bool isBusesLayoutSupported (const BusesLayout& b) const override
    {
        auto o = b.getMainOutputChannelSet();
        return o == b.getMainInputChannelSet() && (o == AudioChannelSet::mono() || o == AudioChannelSet::stereo());
    }

    void prepareToPlay (double rate, int block) override
    {
        fs = rate; maxBlock = jmax (1, block); ch = jmax (1, getTotalNumInputChannels());
        dsp::ProcessSpec spec { fs, (uint32) maxBlock, (uint32) ch };
        for (auto* o : { &osPre, &osInf })
        {
            *o = std::make_unique<dsp::Oversampling<float>> ((size_t) ch, 2, dsp::Oversampling<float>::filterHalfBandPolyphaseIIR, true, true);
            (*o)->initProcessing ((size_t) maxBlock);
        }
        look = roundToInt (fs * 0.003);
        delay.setMaximumDelayInSamples (look + 1); delay.prepare (spec); delay.setDelay ((float) look);
        split.prepare (spec);
        setLatencySamples (look + roundToInt (osPre->getLatencyInSamples() + osInf->getLatencyInSamples()));
        updateFilters();
        for (int c = 0; c < 2; ++c)
        {
            for (int i = 0; i < 7; ++i) { if (c == 1) f[1][i].coefficients = f[0][i].coefficients; f[c][i].reset(); }
            dcX[c] = dcY[c] = 0;
        }
        side.coefficients = new dsp::IIR::Coefficients<float> (Coef::makeBandPass (fs, 6500.0f, 1.2f)); side.reset();
        for (int i = 0; i < 6; ++i) mix[i] = v ("on" + String (i));
        gateEnv = compEnv = dessEnv = slow = 0; gateGain = 1; hold = 0;
    }
    void releaseResources() override {}

    void processBlock (AudioBuffer<float>& buf, MidiBuffer&) override
    {
        ScopedNoDenormals noDenormals;
        updateFilters();
        for (int start = 0; start < buf.getNumSamples(); start += maxBlock)
        {
            const int n = jmin (maxBlock, buf.getNumSamples() - start);
            AudioBuffer<float> part (buf.getArrayOfWritePointers(), ch, start, n);
            chain (part);
        }
    }

    AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const String getName() const override { return "VENUS ONE VOX"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const String getProgramName (int) override { return {}; }
    void changeProgramName (int, const String&) override {}
    void getStateInformation (MemoryBlock& d) override { if (auto x = state.copyState().createXml()) copyXmlToBinary (*x, d); }
    void setStateInformation (const void* d, int s) override
    {
        if (auto x = getXmlFromBinary (d, s)) state.replaceState (ValueTree::fromXml (*x));
    }

private:
    double fs = 44100; int maxBlock = 512, ch = 2, look = 0, hold = 0;
    std::unique_ptr<dsp::Oversampling<float>> osPre, osInf;
    dsp::DelayLine<float, dsp::DelayLineInterpolationTypes::None> delay;
    dsp::LinkwitzRileyFilter<float> split;
    dsp::IIR::Filter<float> f[2][7], side;
    float mix[6] {}, dcX[2] {}, dcY[2] {}, gateEnv = 0, gateGain = 1, compEnv = 0, slow = 0, dessEnv = 0;

    float tc (float ms) const { return std::exp (-1.0f / (0.001f * ms * (float) fs)); }

    void updateFilters()
    {
        auto g = [] (float db) { return Decibels::decibelsToGain (db); };
        const float lf = lowFreqs[(int) v ("lFreq")], hf = jmin (highFreqs[(int) v ("hFreq")], (float) fs * 0.45f);
        *f[0][0].coefficients = Coef::makeLowShelf  (fs, 110.0f, 0.7f, g (1.5f));                        // 73 iron
        *f[0][1].coefficients = Coef::makeHighShelf (fs, 12000.0f, 0.7f, g (1.0f));                      // 73 air
        *f[0][2].coefficients = Coef::makeLowShelf  (fs, lf, 0.6f, g (v ("lBoost") * 1.35f));            // Pultec boost
        *f[0][3].coefficients = Coef::makeLowShelf  (fs, jmin (lf * 4.0f, 500.0f), 0.5f, g (-v ("lCut") * 0.9f)); // Pultec atten
        *f[0][4].coefficients = Coef::makePeakFilter (fs, hf, 0.8f, g (v ("hBoost") * 1.6f));
        *f[0][5].coefficients = Coef::makeHighShelf (fs, jmin (10000.0f, (float) fs * 0.45f), 0.6f, g (-v ("hCut") * 1.6f));
        *f[0][6].coefficients = Coef::makeHighShelf (fs, 18000.0f, 0.7f, 1.0f);
        const float df = jmin (v ("dFreq"), (float) fs * 0.4f);
        if (side.coefficients != nullptr) *side.coefficients = Coef::makeBandPass (fs, df, 1.2f);
        split.setCutoffFrequency (df * 0.7f);
    }

    void chain (AudioBuffer<float>& b)
    {
        const int n = b.getNumSamples();
        float from[6], to[6];
        for (int i = 0; i < 6; ++i)
        {
            from[i] = mix[i];
            const float target = v ("on" + String (i)), step = (float) n / (float) (fs * 0.02);
            to[i] = mix[i] = jlimit (mix[i] - step, mix[i] + step, target);
        }
        auto at = [&] (int m, int s) { return from[m] + (to[m] - from[m]) * (float) s / (float) n; };

        // 1. Gate / expander suave (+ lookahead)
        const float thr = v ("gThr"), range = v ("gRange"), ga = tc (1.0f), gr = tc (150.0f), er = tc (40.0f);
        const bool ahead = v ("look") > 0.5f;
        float maxGate = 0;
        for (int s = 0; s < n; ++s)
        {
            float now = 0, late = 0, d[2] {};
            for (int c = 0; c < ch; ++c)
            {
                const float x = b.getSample (c, s);
                delay.pushSample (c, x); d[c] = delay.popSample (c);
                now = jmax (now, std::abs (x)); late = jmax (late, std::abs (d[c]));
            }
            gateEnv = jmax (ahead ? now : late, gateEnv * er);
            const float level = Decibels::gainToDecibels (gateEnv, -100.0f);
            if (level >= thr) hold = (int) (fs * 0.05);
            const float cut = (level >= thr || hold > 0) ? 0.0f : jmin (range, (thr - level) * 2.0f);
            if (hold > 0) --hold;
            const float target = Decibels::decibelsToGain (-cut), a = target > gateGain ? ga : gr;
            gateGain = target + a * (gateGain - target);
            const float gain = 1.0f + at (0, s) * (gateGain - 1.0f);
            maxGate = jmax (maxGate, -Decibels::gainToDecibels (gain));
            for (int c = 0; c < ch; ++c) b.setSample (c, s, d[c] * gain);
        }
        grGate = maxGate;

        // 2. Preamp estilo 1073: saturacion asimetrica a 4x
        const float drive = Decibels::decibelsToGain (v ("pDrive")), bias = 0.18f, tb = std::tanh (bias);
        const float norm = std::pow (drive, 0.35f) / (drive * (1.0f - tb * tb));
        shape (*osPre, b, from[1], to[1], [&] (float x) { return (std::tanh (drive * x + bias) - tb) * norm; });
        const float pOut = Decibels::decibelsToGain (v ("pOut"));
        for (int c = 0; c < ch; ++c)
        {
            auto* d = b.getWritePointer (c);
            for (int s = 0; s < n; ++s)
            {
                const float x = d[s], y = f[c][1].processSample (f[c][0].processSample (x));
                const float dc = y - dcX[c] + 0.9995f * dcY[c];
                dcX[c] = y; dcY[c] = dc;
                d[s] = x + at (1, s) * (dc * pOut - x);
            }
        }
        preLevel = Decibels::gainToDecibels (b.getMagnitude (0, n), -60.0f);

        // 3. Compresor optico estilo LA-2A (release en dos etapas)
        const bool lim = v ("limit") > 0.5f;
        const float cThr = -v ("cPeak") * 0.45f - 3.0f, slope = lim ? 0.92f : 0.68f, knee = lim ? 4.0f : 12.0f;
        const float ca = tc (10.0f), fast = tc (60.0f), sa = tc (400.0f), sr = tc (2000.0f);
        const float makeup = Decibels::decibelsToGain (v ("cGain"));
        float maxComp = 0;
        for (int s = 0; s < n; ++s)
        {
            float peak = 0;
            for (int c = 0; c < ch; ++c) peak = jmax (peak, std::abs (b.getSample (c, s)));
            const float over = Decibels::gainToDecibels (peak, -100.0f) - cThr;
            const float want = over <= -knee / 2 ? 0.0f : over >= knee / 2 ? over * slope
                               : slope * square (over + knee / 2) / (2 * knee);
            slow = want + (want > slow ? sa : sr) * (slow - want);
            compEnv = want > compEnv ? want + ca * (compEnv - want) : jmax (slow, want + fast * (compEnv - want));
            maxComp = jmax (maxComp, compEnv * at (2, s));
            const float gain = Decibels::decibelsToGain (-compEnv) * makeup;
            for (int c = 0; c < ch; ++c) b.setSample (c, s, b.getSample (c, s) * (1.0f + at (2, s) * (gain - 1.0f)));
        }
        grComp = maxComp;

        // 4. EQ estilo Pultec
        for (int c = 0; c < ch; ++c)
        {
            auto* d = b.getWritePointer (c);
            for (int s = 0; s < n; ++s)
            {
                const float x = d[s]; float y = x;
                for (int i = 2; i < 6; ++i) y = f[c][i].processSample (y);
                d[s] = x + at (3, s) * (y - x);
            }
        }

        // 5. De-esser (Wide / Split)
        const bool isSplit = v ("split") > 0.5f;
        const float dThr = v ("dThr"), amt = v ("dAmt") / 100.0f, da = tc (0.5f), dr = tc (60.0f);
        float maxDess = 0;
        for (int s = 0; s < n; ++s)
        {
            float mono = 0;
            for (int c = 0; c < ch; ++c) mono += b.getSample (c, s) / (float) ch;
            const float key = std::abs (side.processSample (mono));
            dessEnv = key + (key > dessEnv ? da : dr) * (dessEnv - key);
            const float cut = jlimit (0.0f, 18.0f, (Decibels::gainToDecibels (dessEnv, -100.0f) - dThr) * amt * 1.5f);
            const float gain = Decibels::decibelsToGain (-cut);
            maxDess = jmax (maxDess, cut * at (4, s));
            for (int c = 0; c < ch; ++c)
            {
                const float x = b.getSample (c, s); float low, high;
                split.processSample (c, x, low, high);
                const float y = isSplit ? low + high * gain : x * gain;
                b.setSample (c, s, x + at (4, s) * (y - x));
            }
        }
        grDess = maxDess;

        // 6. Power: curva estilo Inflator
        const float k = v ("iCurve"), A = 1.0f + (k + 50) / 100, B = -k / 50, C = (k - 50) / 100,
                    D = 0.0625f - k / 400 + k * k / 40000, wet = v ("iAmt") / 100;
        shape (*osInf, b, from[5], to[5], [&] (float x)
        {
            const float in = jlimit (-1.0f, 1.0f, x), a = std::abs (in), a2 = a * a, a3 = a2 * a;
            const float y = A * a + B * a2 + C * a3 - D * (a2 - 2 * a3 + a2 * a2);
            return x + wet * (std::copysign (y, in) - x);
        });

        outL = Decibels::gainToDecibels (b.getMagnitude (0, 0, n), -60.0f);
        outR = Decibels::gainToDecibels (b.getMagnitude (ch - 1, 0, n), -60.0f);
    }

    template <typename Fn>
    void shape (dsp::Oversampling<float>& os, AudioBuffer<float>& b, float from, float to, Fn fn)
    {
        dsp::AudioBlock<float> block (b);
        auto up = os.processSamplesUp (block);
        const auto len = up.getNumSamples();
        for (size_t c = 0; c < up.getNumChannels(); ++c)
        {
            auto* d = up.getChannelPointer (c);
            for (size_t s = 0; s < len; ++s)
                d[s] += (from + (to - from) * (float) s / (float) len) * (fn (d[s]) - d[s]);
        }
        os.processSamplesDown (block);
    }
};

struct Look : LookAndFeel_V4
{
    Look()
    {
        setColour (ComboBox::backgroundColourId, Colour (0xff0b1830));
        setColour (ToggleButton::tickColourId, Colour (0xff22c8ff));
    }
    void drawRotarySlider (Graphics& g, int x, int y, int w, int h, float pos, float a0, float a1, Slider&) override
    {
        auto r = Rectangle<int> (x, y, w, h).toFloat().reduced (5);
        const float rad = jmin (r.getWidth(), r.getHeight()) / 2, ang = a0 + pos * (a1 - a0);
        const auto c = r.getCentre();
        Path arc; arc.addCentredArc (c.x, c.y, rad, rad, 0, a0, ang, true);
        g.setColour (Colour (0xff22c8ff)); g.strokePath (arc, PathStrokeType (3));
        g.setGradientFill (ColourGradient (Colour (0xffe8edf2), c.x - rad, c.y - rad, Colour (0xff4a525e), c.x + rad, c.y + rad, false));
        g.fillEllipse (Rectangle<float> (rad * 1.55f, rad * 1.55f).withCentre (c));
        g.setColour (Colour (0xff0a1020));
        g.drawLine ({ c.getPointOnCircumference (rad * 0.25f, ang), c.getPointOnCircumference (rad * 0.72f, ang) }, 3);
    }
};

class Editor : public AudioProcessorEditor, private Timer
{
public:
    explicit Editor (Proc& pr) : AudioProcessorEditor (pr), p (pr)
    {
        setLookAndFeel (&lnf);
        int row[6] {};
        for (auto& k : knobs)
        {
            auto* s = sliders.add (new Slider (Slider::RotaryHorizontalVerticalDrag, Slider::TextBoxBelow));
            s->setColour (Slider::textBoxOutlineColourId, Colours::transparentBlack);
            addAndMakeVisible (s);
            sa.add (new AudioProcessorValueTreeState::SliderAttachment (p.state, k.id, *s));
            const int m = k.module, i = row[m]++;
            // EQ en dos columnas; el resto en una
            Rectangle<int> area = m == 3 ? Rectangle<int> (x (m) + 4 + (i % 2) * 91, 190 + (i / 2) * 120, 90, 100)
                                         : Rectangle<int> (x (m) + 40, 190 + i * 110, 110, 92);
            s->setBounds (area);
            auto* l = labels.add (new Label ({}, k.name));
            l->setJustificationType (Justification::centred);
            l->setBounds (area.getX(), area.getY() - 16, area.getWidth(), 16);
            addAndMakeVisible (l);
        }
        for (int i = 0; i < 6; ++i)
            toggle ("on" + String (i), moduleNames[i], { x (i) + 6, 132, 180, 28 });
        toggle ("look",  "Lookahead", { x (0) + 40, 430, 130, 26 });
        toggle ("limit", "Limit",     { x (2) + 55, 430, 100, 26 });
        toggle ("split", "Split",     { x (4) + 55, 512, 100, 22 });
        combo ("lFreq", { x (3) + 6, 520, 86, 24 });
        combo ("hFreq", { x (3) + 97, 520, 86, 24 });
        setSize (1180, 680);
        startTimerHz (30);
    }
    ~Editor() override { setLookAndFeel (nullptr); }

    void paint (Graphics& g) override
    {
        g.setGradientFill (ColourGradient (Colour (0xff071a45), 590, 0, Colour (0xff03060f), 590, 680, false));
        g.fillAll();
        g.setColour (Colours::white);  g.setFont (FontOptions (44.0f, Font::bold));  g.drawText ("VENUS", 30, 20, 260, 46, Justification::left);
        g.setColour (Colour (0xff22c8ff)); g.setFont (FontOptions (24.0f, Font::bold)); g.drawText ("ONE VOX", 34, 66, 200, 28, Justification::left);

        // Bombilla: brillo segun cuanto efecto se aplica
        const Point<float> c (590, 55);
        g.setGradientFill (ColourGradient (Colour (0xffffa62b).withAlpha (0.08f + 0.85f * glow), c.x, c.y,
                                           Colours::transparentBlack, c.x + 60 + 130 * glow, c.y, true));
        g.fillRect (360, 0, 460, 126);
        g.setColour (Colour (0xff8a5a20).interpolatedWith (Colour (0xfffff3c4), glow).withAlpha (0.35f + 0.65f * glow));
        g.fillEllipse (c.x - 30, c.y - 40, 60, 66);
        g.setColour (Colour (0xffc87828).interpolatedWith (Colours::white, glow));
        Path fil; fil.startNewSubPath (c.x - 9, c.y + 24); fil.lineTo (c.x - 12, c.y - 12); fil.lineTo (c.x - 4, c.y - 4);
        fil.lineTo (c.x + 4, c.y - 14); fil.lineTo (c.x + 12, c.y - 12); fil.lineTo (c.x + 9, c.y + 24);
        g.strokePath (fil, PathStrokeType (1.5f + 2 * glow));
        g.setColour (Colour (0xff8d96a6)); g.fillRoundedRectangle (c.x - 15, c.y + 25, 30, 24, 4);

        for (int i = 0; i < 6; ++i)
        {
            const bool on = p.v ("on" + String (i)) > 0.5f;
            auto r = Rectangle<float> ((float) x (i), 126, 190, 420);
            g.setColour (Colour (on ? 0xff102a52 : 0xff0b101c)); g.fillRoundedRectangle (r, 10);
            g.setColour ((i == 5 ? Colour (0xffb050ff) : Colour (0xff22a8ff)).withAlpha (on ? 0.9f : 0.2f));
            g.drawRoundedRectangle (r, 10, 2);
        }
        needle (g, x (1) + 20, 440, (p.preLevel + 40) / 40, "OUTPUT");
        needle (g, x (2) + 20, 462, 1 - p.grComp / 20, "GAIN RED.");
        g.setColour (Colours::white); g.setFont (FontOptions (13.0f));
        g.drawText ("Gate -" + String (p.grGate.load(), 1) + " dB", x (0), 480, 190, 20, Justification::centred);
        g.drawText ("GR -" + String (p.grDess.load(), 1) + " dB", x (4), 535 - 4, 190, 14, Justification::centred);
        meter (g, 580, shownL, "L"); meter (g, 625, shownR, "R");
    }

private:
    static int x (int module) { return 10 + module * 195; }

    void toggle (const String& id, const String& text, Rectangle<int> r)
    {
        auto* t = buttons.add (new ToggleButton (text));
        t->setBounds (r); addAndMakeVisible (t);
        ba.add (new AudioProcessorValueTreeState::ButtonAttachment (p.state, id, *t));
    }
    void combo (const String& id, Rectangle<int> r)
    {
        auto* c = combos.add (new ComboBox());
        c->addItemList (static_cast<AudioParameterChoice*> (p.state.getParameter (id))->choices, 1);
        c->setBounds (r); addAndMakeVisible (c);
        ca.add (new AudioProcessorValueTreeState::ComboBoxAttachment (p.state, id, *c));
    }
    static void needle (Graphics& g, int left, int top, float value, const String& name)
    {
        Rectangle<float> r ((float) left, (float) top, 150, 80);
        g.setColour (Colour (0xfff6d9a0)); g.fillRoundedRectangle (r, 6);
        g.setColour (Colours::black); g.setFont (FontOptions (11.0f));
        g.drawText (name, r.withTrimmedTop (4).withHeight (14), Justification::centred);
        const Point<float> c (r.getCentreX(), r.getBottom() - 4);
        g.drawLine ({ c, c.getPointOnCircumference (58, -0.9f + 1.8f * jlimit (0.0f, 1.0f, value)) }, 2);
    }
    static void meter (Graphics& g, int y, float db, const String& name)
    {
        g.setColour (Colours::white); g.setFont (FontOptions (18.0f)); g.drawText (name, 20, y, 30, 34, Justification::centred);
        for (int i = 0; i < 80; ++i)
        {
            const float at = -48.0f + i * 0.6f;
            const Colour c = at < -18 ? Colours::limegreen : at < -8 ? Colours::gold : at < -2 ? Colours::orange : Colours::red;
            g.setColour (db >= at ? c : c.withAlpha (0.14f));
            g.fillRect (60 + i * 13, y, 10, 34);
        }
    }
    void timerCallback() override
    {
        shownL = jmax (p.outL.load(), shownL - 1.2f);
        shownR = jmax (p.outR.load(), shownR - 1.2f);
        auto on = [this] (int i) { return p.v ("on" + String (i)); };
        const float amount = on (0) * p.grGate / 60 + on (1) * p.v ("pDrive") / 60 + p.grComp / 20
                           + on (3) * (p.v ("lBoost") + p.v ("lCut") + p.v ("hBoost") + p.v ("hCut")) / 40
                           + p.grDess / 30 + on (5) * p.v ("iAmt") / 250;
        glow += 0.25f * (jlimit (0.0f, 1.0f, amount) - glow);
        repaint();
    }

    Proc& p; Look lnf; float glow = 0, shownL = -60, shownR = -60;
    OwnedArray<Slider> sliders; OwnedArray<Label> labels; OwnedArray<ToggleButton> buttons; OwnedArray<ComboBox> combos;
    OwnedArray<AudioProcessorValueTreeState::SliderAttachment> sa;
    OwnedArray<AudioProcessorValueTreeState::ButtonAttachment> ba;
    OwnedArray<AudioProcessorValueTreeState::ComboBoxAttachment> ca;
};

AudioProcessorEditor* Proc::createEditor() { return new Editor (*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Proc(); }
