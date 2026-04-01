import argparse
import logging
import pickle
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def load_annotations(annotation_dir):
    annotation_dir = Path(annotation_dir)
    
    obj_path = annotation_dir / 'object_bbox_and_relationship.pkl'
    person_path = annotation_dir / 'person_bbox.pkl'
    frame_list_path = annotation_dir / 'frame_list.txt'

    # Check if files exist
    if not obj_path.exists() or not person_path.exists() or not frame_list_path.exists():
        logger.error(f"Required files MISSING in {annotation_dir}")
        return None

    # Load annotations
    # Added encoding='latin1' to support potentially older pickles (Python 2)
    with open(obj_path, 'rb') as f:
        object_anno = pickle.load(f, encoding='latin1')

    with open(person_path, 'rb') as f:
        person_anno = pickle.load(f, encoding='latin1')

    frame_list = []
    with open(frame_list_path, 'r') as f:
        for line in f:
            frame_list.append(line.strip())

    logger.info(f"Loaded {len(object_anno)} object annotations")
    logger.info(f"Loaded {len(person_anno)} person annotations")
    logger.info(f"Loaded {len(frame_list)} frames in total")

    return object_anno, person_anno, frame_list

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Modernized ActionGenome annotation loader")
    parser.add_argument("--annotation_dir", default="dataset/ag/annotations",
                        help="Path to annotations folder.")
    args = parser.parse_args()

    rez = load_annotations(args.annotation_dir)
    if rez:
        object_anno, person_anno, frame_list = rez
        logger.info("Verification...")
        
        # Check consistency
        if set(object_anno.keys()) == set(person_anno.keys()):
            logger.info("  Check 1: PASS (Object and person keys match)")
        else:
            logger.warning("  Check 1: FAIL (Object and person keys MISMATCH)")

        if len(object_anno) == len(frame_list):
            logger.info("  Check 2: PASS (Annotation length matches frame list)")
        else:
            # Sometimes frame_list has all frames while annotations only subset
            logger.warning(f"  Check 2: NOTE (Annotation count ({len(object_anno)}) != frame list ({len(frame_list)}))")
