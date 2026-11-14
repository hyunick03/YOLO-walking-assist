"""AI-Hub 10-class baseline + AI-Hub scooter(XML) + Roboflow kickboard.

Creates a reproducible 11-class dataset and a 6-class merged-label dataset,
without altering the 10-class baseline. Source images are HARD LINKED on the
same NTFS volume; no full-size image copies are made during build.

Run `python kickboard_pipeline.py --help` for options.
Requires: pip install pillow pyyaml
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import statistics
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

import yaml
from PIL import Image, ImageDraw, ImageOps

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.webp'}
SPLITS = ('train', 'val', 'test')
NAMES10 = ['person','car','bicycle','motorcycle','truck','pole','tree_trunk','bollard','movable_signage','barricade']
NAMES11 = NAMES10 + ['kickboard']
NAMES6 = ['person','vehicle','two_wheeler','vertical_obstacle','bollard','movable_signage']
ID6 = {0:0, 1:1, 2:2, 3:2, 4:1, 5:3, 6:3, 7:4, 8:5, 9:None, 10:2}
EXPECTED = {'train':10000, 'val':1792, 'test':3906}

@dataclass
class RFItem:
    image: Path
    yolo: list[str]
    areas: list[float]
    original_key: str
    source_split: str


def abort(msg):
    raise RuntimeError(msg)


def get_names(data):
    names = data.get('names')
    if isinstance(names, list):
        return [str(x).strip() for x in names]
    if isinstance(names, dict):
        return [str(names.get(i, names.get(str(i), ''))).strip() for i in range(len(names))]
    abort('data.yaml에 names 목록이 없습니다.')


def get_baseline(path: Path, expected: dict[str,int]):
    f = path / 'data.yaml'
    if not f.is_file():
        abort(f'기존 10종 data.yaml 없음: {f}')
    names = get_names(yaml.safe_load(f.read_text(encoding='utf-8-sig')))
    if names != NAMES10:
        abort(f'기존 데이터셋이 10종 구성이 아닙니다.\n실제: {names}\n예상: {NAMES10}\n11종 후보 데이터셋과 혼동했는지 확인하세요.')
    result = {}
    seen = set()
    for split in SPLITS:
        imdir, labdir = path/'images'/split, path/'labels'/split
        if not imdir.is_dir() or not labdir.is_dir():
            abort(f'images/labels/{split} 폴더 없음')
        imgs = sorted(p for p in imdir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
        labels = sorted(labdir.glob('*.txt'))
        if len(imgs) != expected[split] or len(labels) != expected[split]:
            abort(f'{split} 개수 불일치: 이미지 {len(imgs)}, 라벨 {len(labels)}, 예상 {expected[split]}')
        imap = {p.stem: p for p in imgs}
        if len(imap) != len(imgs) or set(imap) != {p.stem for p in labels}:
            abort(f'{split}: 이미지/라벨 파일명이 1:1 대응하지 않습니다.')
        for p in imgs:
            if p.name in seen:
                abort(f'Train/Val/Test에 중복 이미지 이름: {p.name}')
            seen.add(p.name)
        result[split] = imgs
    print('✅ 10종 Baseline 검증:', {k:len(v) for k,v in result.items()})
    return result


def read_yolo_file(p:Path, valid_ids:set[int]):
    lines = []
    areas = []
    for i,line in enumerate(p.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        v = line.split()
        if len(v) != 5:
            abort(f'라벨 형식 오류: {p}, {i}행 (기대 5개 열)')
        try:
            cid = int(v[0]); xc,yc,bw,bh = map(float,v[1:])
        except ValueError:
            abort(f'숫자 변환 오류: {p}, {i}행')
        if cid not in valid_ids:
            abort(f'클래스 ID 불일치: {p}, {i}행, id={cid}, valid={valid_ids}')
        if not (0 < bw <= 1 and 0 < bh <= 1 and 0 <= xc <= 1 and 0 <= yc <= 1
                and xc-bw/2 >= -1e-4 and xc+bw/2 <= 1.0001
                and yc-bh/2 >= -1e-4 and yc+bh/2 <= 1.0001):
            abort(f'비정상 박스: {p}, {i}행')
        lines.append(f'{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}')
        areas.append(bw*bh*100)
    return lines,areas


def parse_scooter_xml(xml_root:Path, baseline:dict):
    """Only add scooter boxes for images already in the fixed baseline splits."""
    by_name = {p.name:(s,p) for s,ps in baseline.items() for p in ps}
    boxes = defaultdict(list)
    areas = defaultdict(list)
    xmls = [p for p in xml_root.rglob('*.xml') if 'roboflow' not in [part.lower() for part in p.parts]]
    if not xmls: abort(f'AI-Hub XML 없음: {xml_root}')
    all_scooter_boxes=0
    for xml in sorted(xmls):
        ctx = ET.iterparse(xml, events=('start','end'))
        _,root = next(ctx)
        for event,elem in ctx:
            if event != 'end' or elem.tag != 'image':
                continue
            name = PureWindowsPath(elem.get('name','')).name
            scooter = [b for b in elem.findall('box') if b.get('label') == 'scooter']
            all_scooter_boxes += len(scooter)
            if scooter and name in by_name:
                split, image_path = by_name[name]
                if name in boxes:
                    abort(f'XML에서 이미지 {name}의 scooter 어노테이션 중복')
                w,h = int(elem.get('width','0')),int(elem.get('height','0'))
                if w<=0 or h<=0: abort(f'XML 이미지 크기 오류: {name}')
                with Image.open(image_path) as image:
                    actual=image.size
                if actual != (w,h):
                    abort(f'이미지 크기 불일치: {name}, XML {(w,h)}, 실제 {actual}. 좌표계를 먼저 확인해야 합니다.')
                for box in scooter:
                    x1=float(box.get('xtl'));y1=float(box.get('ytl'))
                    x2=float(box.get('xbr'));y2=float(box.get('ybr'))
                    x1=max(0.,min(x1,w));x2=max(0.,min(x2,w))
                    y1=max(0.,min(y1,h));y2=max(0.,min(y2,h))
                    if x2<=x1 or y2<=y1: abort(f'AI-Hub scooter 비정상 박스: {name}')
                    xc=(x1+x2)/(2*w);yc=(y1+y2)/(2*h);bw=(x2-x1)/w;bh=(y2-y1)/h
                    boxes[name].append(f'10 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}')
                    areas[name].append(bw*bh*100)
            root.clear()
    print('✅ AI-Hub scooter XML:',len(xmls),'개 XML, 전체',all_scooter_boxes,
          '개 박스 / 10종 고정 분할 내',sum(map(len,boxes.values())),'개 박스')
    return boxes,areas,all_scooter_boxes


def resolve_rf(path:Path):
    def looks_rf(p):
        return (p/'data.yaml').is_file() and (p/'train'/'images').is_dir() and (p/'train'/'labels').is_dir()
    if looks_rf(path): return path
    if not path.is_dir(): abort(f'Roboflow 압축 해제 폴더를 찾지 못했습니다: {path}')
    found = [p.parent for p in path.rglob('data.yaml') if looks_rf(p.parent)]
    found = sorted(set(found))
    if len(found) != 1:
        abort('Roboflow 데이터셋 폴더를 하나로 특정하지 못했습니다. 후보: '+str(found[:10])+'\n--rf에 data.yaml과 train/이 있는 폴더를 지정하세요.')
    return found[0]


def load_rf(rf_root:Path, rf_class:str):
    config=yaml.safe_load((rf_root/'data.yaml').read_text(encoding='utf-8-sig'))
    names=get_names(config)
    normalized=[n.lower().replace('-','_').replace(' ','_') for n in names]
    target=rf_class.lower().replace('-','_').replace(' ','_')
    ids=[i for i,n in enumerate(normalized) if n==target]
    if len(ids)!=1:
        abort(f'Roboflow 원본 names={names}. "{rf_class}" 클래스를 정확히 하나 찾지 못함. --rf-class로 명칭 지정 후 샘플 육안 확인.')
    tid=ids[0]
    count=Counter()
    grouped=defaultdict(list)
    others=[]
    missing=[]
    all_area=[]
    for img in sorted((rf_root/'train'/'images').iterdir()):
        if not img.is_file() or img.suffix.lower() not in IMG_EXTS: continue
        lbl=rf_root/'train'/'labels'/f'{img.stem}.txt'
        if not lbl.is_file():
            missing.append(img.name);continue
        # Verify every source class ID. Also accept valid YOLO polygon lines
        # by converting the polygon's tight enclosing rectangle to a bbox.
        lines=[];areas=[]
        for lineno,raw in enumerate(lbl.read_text(encoding='utf-8-sig').splitlines(),1):
            if not raw.strip(): continue
            v=raw.split()
            try:
                cid=int(v[0]); nums=[float(t) for t in v[1:]]
            except (ValueError, IndexError):
                abort(f'RF 라벨 숫자 형식 오류: {lbl}, {lineno}행')
            if cid not in set(range(len(names))):
                abort(f'RF 클래스 ID 오류: {lbl}, {lineno}행, id={cid}')
            if len(nums)==4:
                xc,yc,bw,bh=nums
            elif len(nums)>=6 and len(nums)%2==0:
                xs=nums[::2];ys=nums[1::2]
                x1,x2=min(xs),max(xs);y1,y2=min(ys),max(ys)
                xc,yc,bw,bh=(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1
            else:
                abort(f'RF 라벨 열 수 오류: {lbl}, {lineno}행')
            if not (0<bw<=1 and 0<bh<=1 and 0<=xc<=1 and 0<=yc<=1 and
                    xc-bw/2>=-1e-4 and xc+bw/2<=1.0001 and
                    yc-bh/2>=-1e-4 and yc+bh/2<=1.0001):
                abort(f'RF 박스 범위 오류: {lbl}, {lineno}행')
            lines.append(f'{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}')
            areas.append(bw*bh*100)
        new=[];new_areas=[]
        for l,area in zip(lines,areas):
            cid=int(l.split()[0]);count[names[cid]]+=1
            if cid != tid:
                others.append((img.name,names[cid]))
                continue
            new.append('10'+l[l.index(' '):]);new_areas.append(area)
        if not new: continue
        key=img.stem.split('.rf.')[0]
        grouped[key].append(RFItem(img,new,new_areas,key,'train'))
        all_area.extend(new_areas)
    if missing: abort(f'Roboflow Train 이미지 중 라벨 누락 {len(missing)}장, 예: {missing[:5]}')
    if others:
        abort(f'⚠️ Roboflow 다중 클래스 라벨 탐지: {len(others)}개. 처음 5개: {others[:5]}.\n다른 객체를 킥보드로 바꾸거나 무단 제거하지 않도록 중단했습니다. 원본 클래스 매핑과 라벨 정책을 별도 검토하세요.')
    print('✅ Roboflow 원본 names:',names,'/ 킥보드 id:',tid)
    print('   train 킥보드 원본 그룹',len(grouped),'개, 박스',count[names[tid]],'개')
    return grouped,count


def pick_rf(groups, n:int, seed:int):
    rnd=random.Random(seed)
    keys=sorted(groups)
    if len(keys)<n: abort(f'중복 원본 그룹 기준 킥보드 이미지 부족: {len(keys)}개 < 요청 {n}개')
    chosen_keys=rnd.sample(keys,n)
    return [rnd.choice(groups[k]) for k in chosen_keys]


def contact_sheet(records, path:Path, title:str, num=20):
    if not records:return
    chosen=records[:num]
    cell_w,cell_h=260,194
    cols=4;rows=(len(chosen)+cols-1)//cols
    sheet=Image.new('RGB',(cols*cell_w,rows*cell_h+30),'white')
    draw=ImageDraw.Draw(sheet)
    draw.text((8,8),title,fill='black')
    for idx,(img_path,lines) in enumerate(chosen):
        try:
            with Image.open(img_path) as im:
                im=ImageOps.exif_transpose(im).convert('RGB')
            w,h=im.size
            ann=ImageDraw.Draw(im)
            for line in lines:
                v=line.split();xc,yc,bw,bh=map(float,v[1:])
                ann.rectangle(((xc-bw/2)*w,(yc-bh/2)*h,(xc+bw/2)*w,(yc+bh/2)*h),outline='#f54242',width=max(3,w//400))
            im.thumbnail((cell_w-8,cell_h-28))
            x=(idx%cols)*cell_w+4;y=(idx//cols)*cell_h+34
            sheet.paste(im,(x,y));draw.text((x,y+cell_h-25),img_path.name[:33],fill='black')
        except Exception as exc:
            print('미리보기 생성 실패:',img_path,exc)
    path.parent.mkdir(parents=True,exist_ok=True)
    sheet.save(path,quality=85)


def median_or_none(a):return round(statistics.median(a),4) if a else None


def audit(args):
    base=args.base.resolve();xml=args.xml.resolve();rf=resolve_rf(args.rf.resolve())
    baseline=get_baseline(base,args.expected)
    sco,areas,total=parse_scooter_xml(xml,baseline)
    groups,counts=load_rf(rf,args.rf_class)
    chosen=pick_rf(groups,args.n_rf,args.seed)
    out=args.out/'audit'
    out.mkdir(parents=True,exist_ok=True)
    bysplit={s:{p.name for p in ps} for s,ps in baseline.items()}
    split_count={s:{'images':sum(name in names for name in sco),'boxes':sum(len(sco[name]) for name in names if name in sco)} for s,names in bysplit.items()}
    rfareas=[v for item in chosen for v in item.areas]
    ai_areas=[v for a in areas.values() for v in a]
    report={'baseline':str(base),'xml_root':str(xml),'rf_root':str(rf),'rf_names':get_names(yaml.safe_load((rf/'data.yaml').read_text(encoding='utf-8-sig'))),
            'rf_class':args.rf_class,'n_rf':args.n_rf,'seed':args.seed,
            'baseline_images':{s:len(ps) for s,ps in baseline.items()},
            'aihub_scooter_all_xml_boxes':total,'aihub_scooter_in_baseline':split_count,
            'roboflow_train_unique_filename_groups':len(groups),'roboflow_class_box_counts':dict(counts),
            'rf_selected_images':len(chosen),'rf_selected_boxes':sum(len(t.yolo) for t in chosen),
            'rf_median_bbox_area_percent':median_or_none(rfareas),'aihub_median_bbox_area_percent':median_or_none(ai_areas),
            'flags':['RF 파일명 .rf. 이전 기준 중복 제거는 근사치이며 시각적 중복 전체 검사는 아님',
                     'AI-Hub scooter와 RF kickboard 라벨 정의를 이미지로 대조해야 함',
                     'Roboflow 이미지는 다른 10종 대상 객체의 미라벨 여부를 육안 확인해야 함',
                     'Val/Test 킥보드 표본 수가 적으므로 추정 성능 불확실성이 큼',
                     '촬영 장소/유사 이미지 누수 검증은 별도 필요']}
    (out/'audit_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    contact_sheet([(t.image,t.yolo) for t in chosen[:24]],out/'roboflow_sample.jpg','Roboflow kickboard bounding boxes',24)
    ai_preview=[]
    for s,ps in baseline.items():
        ai_preview.extend((p,sco[p.name]) for p in ps if p.name in sco)
    contact_sheet(ai_preview[:24],out/'aihub_scooter_sample.jpg','AI-Hub scooter bounding boxes',24)
    with (out/'rf_selection_preview.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f);writer.writerow(['rf_image_name','dedup_group','num_kickboard_boxes'])
        for t in chosen:writer.writerow([t.image.name,t.original_key,len(t.yolo)])
    print('\n========== AUDIT SUMMARY ==========')
    print(json.dumps({k:v for k,v in report.items() if k not in ('baseline','xml_root','rf_root','flags')},ensure_ascii=False,indent=2))
    print('📁 검토할 파일:',out)
    print('⚠️ 미리보기 사진을 직접 검토하고, RF 라이선스와 소스 정의를 확인하기 전에는 정식 학습에 투입하지 마세요.')
    return baseline,sco,chosen,report


def link_or_abort(src:Path,dest:Path):
    try:os.link(src,dest)
    except OSError as e:abort(f'하드 링크 실패: {src} → {dest}\n원본과 출력이 같은 NTFS 볼륨인지 확인하세요. 원본 보호를 위해 자동 복사하지 않습니다. 원인: {e}')


def write_yaml(root:Path,names):
    y={'path':root.resolve().as_posix(),'train':'images/train','val':'images/val','test':'images/test','names':{i:name for i,name in enumerate(names)}}
    (root/'data.yaml').write_text(yaml.safe_dump(y,allow_unicode=True,sort_keys=False),encoding='utf-8')


def to_6(lines):
    out=[]
    for line in lines:
        v=line.split(' ',1);nid=ID6[int(v[0])]
        if nid is not None:out.append(f'{nid} {v[1]}')
    return out


def validate_created(root:Path,names,expect):
    assert get_names(yaml.safe_load((root/'data.yaml').read_text(encoding='utf-8'))) == names
    for s,n in expect.items():
        imgs=[p for p in (root/'images'/s).iterdir() if p.suffix.lower() in IMG_EXTS]
        labs=list((root/'labels'/s).glob('*.txt'))
        if len(imgs)!=n or len(labs)!=n or {p.stem for p in imgs}!={p.stem for p in labs}:
            abort(f'생성된 {root.name} {s} 이미지/라벨 불일치')
        for lab in labs:read_yolo_file(lab,set(range(len(names))))


def build(args):
    report_path=args.out/'audit'/'audit_summary.json'
    if not report_path.is_file():abort('먼저 audit 명령을 실행해 시각 자료와 보고서를 확인하세요.')
    if not args.reviewed:abort('육안 검토를 마쳤다면 build 명령에 --reviewed 옵션을 명시하세요.')
    baseline,sco,rfsel,report=audit(args)  # fresh validation, same deterministic sample
    roots={11:args.out/'dataset_11_kickboard',6:args.out/'dataset_6_tw_kickboard'}
    for dst in roots.values():
        if dst.exists():abort(f'기존 결과를 덮어쓰지 않도록 중단: {dst}')
    args.out.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix='.__kickboard_build_',dir=args.out))
    summary={}; rf_rows=[]
    try:
        for k,names in ((11,NAMES11),(6,NAMES6)):
            dst=tmp/roots[k].name
            for split in SPLITS:
                (dst/'images'/split).mkdir(parents=True,exist_ok=True)
                (dst/'labels'/split).mkdir(parents=True,exist_ok=True)
            write_yaml(dst,names)
        counts={11:Counter(),6:Counter()}
        manifest=[]
        for split,imgs in baseline.items():
            for idx,im in enumerate(imgs,1):
                base_label=args.base/'labels'/split/f'{im.stem}.txt'
                base_lines,_=read_yolo_file(base_label,set(range(10)))
                augmented=base_lines+sco.get(im.name,[])
                for k in (11,6):
                    dst=tmp/roots[k].name
                    link_or_abort(im,dst/'images'/split/im.name)
                    lines=augmented if k==11 else to_6(augmented)
                    (dst/'labels'/split/f'{im.stem}.txt').write_text('\n'.join(lines)+('\n' if lines else ''),encoding='utf-8')
                    counts[k][split]+=1
                manifest.append([split,im.name,'aihub',len(sco.get(im.name,[])),''])
            print(f'{split}: AI-Hub {len(imgs):,}장 처리 완료')
        for item in rfsel:
            new_name='rf_kickboard_'+item.image.name
            # Very unlikely but fail on filename collisions, not silent overwrite.
            for k in (11,6):
                dst=tmp/roots[k].name
                outim=dst/'images'/'train'/new_name
                if outim.exists():abort(f'Roboflow 파일명 중복: {new_name}')
                link_or_abort(item.image,outim)
                lines=item.yolo if k==11 else to_6(item.yolo)
                (dst/'labels'/'train'/f'{Path(new_name).stem}.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
                counts[k]['train']+=1
            manifest.append(['train',new_name,'roboflow',len(item.yolo),item.original_key])
            rf_rows.append([item.image.name,new_name,item.original_key,len(item.yolo)])
        for k in (11,6):
            dst=tmp/roots[k].name
            with (dst/'manifest.csv').open('w',newline='',encoding='utf-8-sig') as f:
                writer=csv.writer(f);writer.writerow(['split','image_name','source','kickboard_boxes','rf_original_group']);writer.writerows(manifest)
            note=('10종 기준 분할을 변경하지 않음. 11종: kickboard=10번; 6종: two_wheeler=자전거+오토바이+킥보드; barricade 제외.\n'
                  'Roboflow 이미지는 Train에만 추가, Val/Test는 AI-Hub 이미지 유지.\n'
                  '추가 데이터는 기술 검사를 통과해도 라벨 완전성과 도메인 일반화가 보장되지 않음.\n'
                  '팀원 공유 전 AI-Hub 및 Roboflow 원본 데이터 배포 권한을 확인해야 함.\n')
            (dst/'README_검증사항.txt').write_text(note,encoding='utf-8')
            validate_created(dst,NAMES11 if k==11 else NAMES6,{'train':len(baseline['train'])+len(rfsel),'val':len(baseline['val']),'test':len(baseline['test'])})
            summary[k]={'folder':roots[k].name,'class_names':NAMES11 if k==11 else NAMES6,'images':dict(counts[k])}
        # Only commit after all generated files pass checks.
        (tmp/roots[11].name).rename(roots[11])
        (tmp/roots[6].name).rename(roots[6])
        # The stage directory is temporary; update paths AFTER the final rename.
        write_yaml(roots[11],NAMES11)
        write_yaml(roots[6],NAMES6)
        (args.out/'build_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
        print('\n🎉 두 실험용 데이터셋 생성 완료')
        print(json.dumps(summary,ensure_ascii=False,indent=2))
        print('주의: 11종과 6종의 전체 mAP를 그대로 비교하면 공정하지 않습니다.')
    finally:
        if tmp.exists():shutil.rmtree(tmp,ignore_errors=True)


def relocate(args):
    for folder,names in (('dataset_11_kickboard',NAMES11),('dataset_6_tw_kickboard',NAMES6)):
        d=args.out/folder
        if d.exists():
            write_yaml(d,names)
            print('data.yaml 경로 갱신:',d)


def create_code_pack(args):
    """Portable metadata + code ONLY: excludes source images/labels/licenses."""
    import zipfile
    dest=args.out/'TEAM_HANDOFF_CODE_ONLY.zip'
    script=Path(__file__).resolve()
    readme=script.parent/'README_팀원용.md'
    args.out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.write(script,script.name)
        if readme.is_file():z.write(readme,readme.name)
        for p in (args.out/'audit'/'audit_summary.json',args.out/'build_summary.json'):
            if p.is_file():z.write(p,p.name)
    print('✅ 이미지 원본 없이 코드와 보고서만 압축:',dest)
    print('AI-Hub 공식 FAQ는 원본 및 단순 가공 데이터의 외부 공유·재배포를 제한합니다.')


def main():
    ap=argparse.ArgumentParser(description='킥보드 데이터 검증 → 기존 10종과 통합 → 11종/6종 별도 생성')
    ap.add_argument('command',choices=['audit','build','relocate','code-pack'])
    ap.add_argument('--base',type=Path,default=Path(r'C:\YOLO_dataset_linked'),help='정상 검증된 AI-Hub 10종 데이터셋')
    ap.add_argument('--xml',type=Path,default=Path(r'C:\빅분실'),help='AI-Hub 원본 XML 폴더(상위폴더 가능)')
    ap.add_argument('--rf',type=Path,default=Path(r'C:\빅분실\roboflow'),help='Roboflow 압축해제 폴더, data.yaml 및 train/images 필요')
    ap.add_argument('--rf-class',default='kickboard',help='RF data.yaml에 실제로 기록된 정확한 킥보드 클래스 명칭')
    ap.add_argument('--out',type=Path,default=Path(r'C:\YOLO_kickboard_experiments'),help='기존 데이터셋과 다른 새 출력 폴더')
    ap.add_argument('--n-rf',type=int,default=1000,help='Roboflow Train 중 원본그룹 중복 제한 후 추가할 이미지')
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--reviewed',action='store_true',help='검토 이미지 및 원본 클래스 정의 육안 확인 완료')
    ap.add_argument('--expected-train',type=int,default=10000)
    ap.add_argument('--expected-val',type=int,default=1792)
    ap.add_argument('--expected-test',type=int,default=3906)
    args=ap.parse_args()
    args.expected={'train':args.expected_train,'val':args.expected_val,'test':args.expected_test}
    if args.command=='audit':audit(args)
    elif args.command=='build':build(args)
    elif args.command=='relocate':relocate(args)
    elif args.command=='code-pack':create_code_pack(args)

if __name__=='__main__':main()
